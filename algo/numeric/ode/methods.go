package ode

import (
	"context"
	"go-toolkit/algo/numeric/ode/internal/scheme"
)

// explicit evaluates a Runge-Kutta tableau using reusable stage storage.
func (w *workspace) explicit(ctx context.Context, t, t1 float64, y, out []float64, estimate bool) error {
	return scheme.Explicit(ctx, w.spec.Table, t, t1, y, out, w.stage, w.k, w.error, estimate,
		func(_ context.Context, v []float64) error { clear(v); return nil },
		func(_ context.Context, d, x []float64, a float64) error {
			for i, v := range x {
				d[i] += a * v
			}
			return nil
		},
		w.eval,
		func(_ context.Context, v []float64) error {
			for _, x := range v {
				if !scheme.Finite(x) {
					return ErrNonFinite
				}
			}
			return nil
		})
}

func (w *workspace) step(ctx context.Context, t, t1 float64, y, out []float64, lastH float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if w.spec.Table != nil {
		return w.explicit(ctx, t, t1, y, out, false)
	}
	return w.implicit(ctx, t, t1, y, out, lastH)
}

func (w *workspace) adaptive(ctx context.Context, t, t1 float64, y []float64) (float64, error) {
	err := scheme.Adaptive(ctx, w.spec, t, t1, y, w.next, w.coarse, w.half, w.error, w.explicit,
		func(c context.Context, t, t1 float64, y, out []float64) error { return w.step(c, t, t1, y, out, 0) },
		func(_ context.Context, d, a, b []float64, denom float64) error {
			for i, v := range a {
				d[i] = (v - b[i]) / denom
			}
			return nil
		})
	if err != nil {
		return 0, err
	}
	return w.weightedNorm(y, w.next, w.error), nil
}
