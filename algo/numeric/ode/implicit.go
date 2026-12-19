package ode

import (
	"context"
	"go-toolkit/algo/numeric/ode/internal/scheme"

	"go-toolkit/algo/numeric/differentiation"
	"go-toolkit/algo/numeric/nonlinear"
)

// The implicit residual is z-base-gamma*f(te, (1-theta)*y+theta*z).
// Backward Euler, trapezoidal, midpoint and BDF2 differ only in these data.
func (w *workspace) implicit(ctx context.Context, t, t1 float64, y, out []float64, lastH float64) error {
	f := scheme.Implicit(w.o.Method, t, t1, lastH)
	te, theta, gamma := f.Time, f.Theta, f.Gamma
	copy(w.base, y)
	if f.OldRHS != 0 {
		if err := w.eval(ctx, t, y, w.rhs); err != nil {
			return err
		}
		for i, v := range w.rhs {
			w.base[i] += f.OldRHS * v
		}
	}
	if f.History != 0 {
		for i, v := range y {
			w.base[i] = v + f.History*(v-w.previous[i])
		}
	}
	for _, v := range w.base {
		if !scheme.Finite(v) {
			return ErrNonFinite
		}
	}
	// A constant predictor avoids an unstable explicit Euler guess on stiff
	// problems. Newton damping is supplied by the reusable nonlinear solver.
	copy(out, y)
	evaluationState := func(z []float64) []float64 {
		if theta == 1 {
			return z
		}
		for i, v := range z {
			w.state[i] = (1-theta)*y[i] + theta*v
		}
		return w.state
	}
	residual := func(c context.Context, z, r []float64) error {
		if err := w.eval(c, te, evaluationState(z), w.rhs); err != nil {
			if err == ErrNonFinite {
				return nonlinear.ErrNonFinite
			}
			return err
		}
		for i, v := range z {
			r[i] = (v - w.base[i]) - gamma*w.rhs[i]
		}
		return nil
	}
	jac := func(c context.Context, z, j []float64) error {
		state := evaluationState(z)
		w.stats.JacobianEvaluations++
		if w.p.Jacobian != nil {
			if err := w.p.Jacobian(c, te, state, j); err != nil {
				return &scheme.CallbackError{Kind: "Jacobian", Err: err}
			}
		} else {
			if err := w.eval(c, te, state, w.rhsBase); err != nil {
				return err
			}
			f := func(c context.Context, x, out []float64) error { return w.eval(c, te, x, out) }
			if err := w.diff.Forward(c, f, state, w.rhsBase, j); err != nil {
				if err == differentiation.ErrNonFinite {
					return ErrNonFinite
				}
				return err
			}
		}
		n := len(z)
		for i := range j {
			j[i] *= -gamma * theta
		}
		for i := 0; i < n; i++ {
			j[i*n+i] += 1
		}
		return c.Err()
	}
	norm := func(z, r []float64) float64 { return w.weightedNorm(y, z, r) }
	stats, err := w.newton.Solve(ctx, out, residual, jac, norm, w.o.Newton)
	w.stats.NewtonIterations += stats.Iterations
	w.stats.LinearSolves += stats.LinearSolves
	w.stats.NewtonBacktracks += stats.Backtracks
	return err
}
