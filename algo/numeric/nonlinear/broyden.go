package nonlinear

import (
	"context"
	"errors"
	"fmt"
	"math"

	"go-toolkit/algo/numeric/differentiation"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/direct"
)

type BroydenOptions struct {
	Newton       NewtonOptions
	RefreshEvery int // default 10 accepted updates
}
type BroydenStats struct {
	NewtonStats
	ResidualEvaluations, JacobianEvaluations, RankOneUpdates int
}

// BroydenWorkspace reuses a dense approximate Jacobian. Good Broyden updates
// use the actually accepted (possibly damped) step. Periodic refresh and a
// singular-factor retry guard against degradation. Not concurrent-safe.
type BroydenWorkspace struct {
	work                      dampedWorkspace
	fd                        differentiation.JacobianWorkspace
	jac, factor, unit, change []float64
}

func (w *BroydenWorkspace) Solve(ctx context.Context, x []float64, residual, jacobian Function, norm Norm, o BroydenOptions) (BroydenStats, error) {
	var stats BroydenStats
	n := len(x)
	if ctx == nil || residual == nil || n == 0 || n > math.MaxInt/n || o.RefreshEvery < 0 {
		return stats, ErrInvalidOptions
	}
	if err := defaults(&o.Newton); err != nil {
		return stats, err
	}
	if err := ctx.Err(); err != nil {
		return stats, err
	}
	if o.RefreshEvery == 0 {
		o.RefreshEvery = 10
	}
	linear := o.Newton.LinearSolve
	if linear == nil {
		linear = direct.SolveInPlace
	}
	w.jac = grow(w.jac, n*n)
	w.factor = grow(w.factor, n*n)
	w.unit = grow(w.unit, n)
	w.change = grow(w.change, n)
	f := func(ctx context.Context, x, r []float64) error {
		stats.ResidualEvaluations++
		return residual(ctx, x, r)
	}
	age := o.RefreshEvery
	refresh := func() error {
		stats.JacobianEvaluations++
		if jacobian == nil {
			if err := w.fd.Forward(ctx, differentiation.Function(f), x, w.work.residual, w.jac); err != nil {
				return fmt.Errorf("Broyden finite differences: %w", err)
			}
		} else if err := evaluate(ctx, jacobian, x, w.jac); err != nil {
			return err
		}
		age = 0
		return nil
	}
	solve := func() error {
		copy(w.factor, w.jac)
		for i, v := range w.work.residual {
			w.work.delta[i] = -v
		}
		stats.LinearSolves++
		return linear(ctx, n, w.factor, w.work.delta)
	}
	correction := func() error {
		if age >= o.RefreshEvery {
			if err := refresh(); err != nil {
				return err
			}
		}
		err := solve()
		if errors.Is(err, direct.ErrSingular) && age > 0 {
			if err = refresh(); err != nil {
				return err
			}
			err = solve()
		}
		if err != nil {
			return fmt.Errorf("Broyden linear solve: %w", err)
		}
		return nil
	}
	update := func() {
		for i := range x {
			w.unit[i] = w.work.trial[i] - x[i]
		}
		size := num.Norm(w.unit)
		if size == 0 || !finite(size) {
			age = o.RefreshEvery
			return
		}
		for i := range x {
			w.unit[i] /= size
		}
		for i := range x {
			v := (w.work.trialResidual[i] - w.work.residual[i]) / size
			for j, u := range w.unit {
				v -= w.jac[i*n+j] * u
			}
			w.change[i] = v
		}
		for i, v := range w.change {
			for j, u := range w.unit {
				w.jac[i*n+j] += v * u
			}
		}
		if !num.AllFinite(w.jac) {
			age = o.RefreshEvery
			return
		}
		stats.RankOneUpdates++
		age++
	}
	err := w.work.run(ctx, x, f, norm, o.Newton, &stats.NewtonStats, correction, update)
	return stats, err
}
