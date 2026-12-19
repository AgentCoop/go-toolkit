package accelerated

import (
	"context"
	"errors"
	"fmt"
	"math"

	"go-toolkit/algo/numeric/internal/newton"
	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/ode"
	"go-toolkit/algo/numeric/ode/internal/scheme"
	"go-toolkit/compute/ops/lapack"
)

// linearError preserves the LAPACK failure and maps it to the common
// recoverable numerical sentinels used by the adaptive controller.
func linearError(err error) error {
	switch {
	case errors.Is(err, lapack.ErrSingular):
		return fmt.Errorf("%w: %w", direct.ErrSingular, err)
	case errors.Is(err, lapack.ErrNonFinite):
		return fmt.Errorf("%w: %w", direct.ErrNonFinite, err)
	default:
		return err
	}
}
func (w *workspace) implicit(ctx context.Context, t, t1 float64, y, out vec, lastH float64) error {
	f := scheme.Implicit(w.o.Method, t, t1, lastH)
	if err := w.copy(ctx, w.base, y); err != nil {
		return err
	}
	if f.OldRHS != 0 {
		if err := w.eval(ctx, t, y, w.rhs); err != nil {
			return err
		}
		if err := w.axpy(ctx, w.base, w.rhs, f.OldRHS); err != nil {
			return err
		}
	}
	if f.History != 0 {
		if err := w.ew.Sub(ctx, w.exec, w.state, y, w.previous); err != nil {
			return err
		}
		if err := w.axpy(ctx, w.base, w.state, f.History); err != nil {
			return err
		}
	}
	if err := w.checkFinite(ctx, w.base); err != nil {
		return err
	}
	if err := w.copy(ctx, out, y); err != nil {
		return err
	}
	evaluationState := func(z vec) (vec, error) {
		if f.Theta == 1 {
			return z, nil
		}
		if err := w.copy(ctx, w.state, y); err != nil {
			return vec{}, err
		}
		if err := w.scale(ctx, w.state, 1-f.Theta); err != nil {
			return vec{}, err
		}
		if err := w.axpy(ctx, w.state, z, f.Theta); err != nil {
			return vec{}, err
		}
		return w.state, nil
	}
	evaluate := func(z, r vec) (float64, error) {
		state, err := evaluationState(z)
		if err != nil {
			return 0, err
		}
		if err := w.eval(ctx, f.Time, state, w.rhs); err != nil {
			if err == ode.ErrNonFinite {
				return 0, newton.ErrNonFinite
			}
			return 0, err
		}
		if err := w.ew.Sub(ctx, w.exec, r, z, w.base); err != nil {
			return 0, err
		}
		if err := w.axpy(ctx, r, w.rhs, -f.Gamma); err != nil {
			return 0, err
		}
		return w.weightedNorm(ctx, y, z, r)
	}
	var stats newton.Stats
	current := func() (float64, error) { return evaluate(out, w.residual) }
	correction := func() error {
		state, err := evaluationState(out)
		if err != nil {
			return err
		}
		w.stats.JacobianEvaluations++
		if w.p.Jacobian != nil {
			if err := w.fill(ctx, w.jacFlat, math.NaN()); err != nil {
				return err
			}
			if err := w.p.Jacobian(ctx, w.exec, f.Time, state, w.jac); err != nil {
				return &scheme.CallbackError{Kind: "Jacobian", Err: err}
			}
		} else if err := w.differentiate(ctx, f.Time, state); err != nil {
			return err
		}
		// Form I - gamma*theta*df/dy in the resident dense workspace.
		if err := w.scale(ctx, w.jacFlat, -f.Gamma*f.Theta); err != nil {
			return err
		}
		if err := w.axpy(ctx, w.diagonal, w.ones, 1); err != nil {
			return err
		}
		if err := w.checkFinite(ctx, w.jacFlat); err != nil {
			return err
		}
		if err := w.copy(ctx, w.delta, w.residual); err != nil {
			return err
		}
		if err := w.scale(ctx, w.delta, -1); err != nil {
			return err
		}
		b, err := w.delta.AsColumnMatrix()
		if err != nil {
			return err
		}
		stats.LinearSolves++
		if err := lapack.Float64().GESV(ctx, w.exec, w.jac, b, w.piv); err != nil {
			return linearError(err)
		}
		return w.checkFinite(ctx, w.delta)
	}
	trial := func(lambda float64) (float64, error) {
		if err := w.copy(ctx, w.trial, out); err != nil {
			return 0, err
		}
		if err := w.axpy(ctx, w.trial, w.delta, lambda); err != nil {
			return 0, err
		}
		return evaluate(w.trial, w.trialResidual)
	}
	accept := func() error {
		if err := w.copy(ctx, out, w.trial); err != nil {
			return err
		}
		return w.copy(ctx, w.residual, w.trialResidual)
	}
	o := w.o.Newton
	err := newton.Iterate(ctx, newton.Limits{Tolerance: o.Tolerance, MinIterations: o.MinIterations, MaxIterations: o.MaxIterations, MaxBacktracks: o.MaxBacktracks}, &stats, current, correction, trial, accept)
	w.stats.NewtonIterations += stats.Iterations
	w.stats.LinearSolves += stats.LinearSolves
	w.stats.NewtonBacktracks += stats.Backtracks
	return err
}

// differentiate approximates df/dy using resident forward differences. Even
// perturbation selection and actual representable delta are device-side;
// only the existing scalar finite checks cross to the controller.
func (w *workspace) differentiate(ctx context.Context, t float64, state vec) error {
	if err := w.eval(ctx, t, state, w.rhsBase); err != nil {
		return err
	}
	if err := w.copy(ctx, w.perturbed, state); err != nil {
		return err
	}
	const sqrtEps = 1.4901161193847656e-8
	e := w.exec
	broadcast, err := strided(w.fdDelta, state.Len(), 0)
	if err != nil {
		return err
	}
	for j := 0; j < state.Len(); j++ {
		xj, err := state.Slice(j, j+1)
		if err != nil {
			return err
		}
		pj, err := w.perturbed.Slice(j, j+1)
		if err != nil {
			return err
		}
		// d=sqrt(eps)*max(1,abs(xj)), try xj+d; fall back to xj-d
		// if positive perturbation would overflow.
		if err := w.ew.Abs(ctx, e, w.fdDelta, xj); err != nil {
			return err
		}
		if err := w.ew.Clamp(ctx, e, w.fdDelta, w.fdDelta, 1, math.MaxFloat64); err != nil {
			return err
		}
		if err := w.scale(ctx, w.fdDelta, sqrtEps); err != nil {
			return err
		}
		if err := w.ew.Add(ctx, e, w.fdPlus, xj, w.fdDelta); err != nil {
			return err
		}
		if err := w.ew.Sub(ctx, e, w.fdMinus, xj, w.fdDelta); err != nil {
			return err
		}
		if err := w.ew.IsFinite(ctx, e, w.fdMask, w.fdPlus); err != nil {
			return err
		}
		if err := w.ew.Where(ctx, e, pj, w.fdMask, w.fdPlus, w.fdMinus); err != nil {
			return err
		}
		if err := w.ew.Sub(ctx, e, w.fdDelta, pj, xj); err != nil {
			return err
		}
		if err := w.eval(ctx, t, w.perturbed, w.fdValues); err != nil {
			return err
		}
		if err := w.copy(ctx, pj, xj); err != nil {
			return err
		}
		if err := w.ew.Sub(ctx, e, w.fdValues, w.fdValues, w.rhsBase); err != nil {
			return err
		}
		col, err := w.jac.Col(j)
		if err != nil {
			return err
		}
		if err := w.ew.Div(ctx, e, col, w.fdValues, broadcast); err != nil {
			return err
		}
	}
	return w.checkFinite(ctx, w.jacFlat)
}
