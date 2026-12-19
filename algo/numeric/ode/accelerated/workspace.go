package accelerated

import (
	"context"
	"math"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/algo/numeric/ode/internal/scheme"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type vec = view.Vector[float64]
type workspace struct {
	p                                      Problem
	o                                      Options
	spec                                   scheme.Spec
	stats                                  *ode.Stats
	exec                                   *compute.Execution
	ops                                    vector.Operations[float64]
	ew                                     elementwise.Operations[float64]
	next, previous, coarse, half, estimate vec
	stage                                  vec
	k                                      []vec
	normA, normB, atol                     vec

	base, state, rhs, rhsBase, perturbed, fdValues vec
	residual, trial, trialResidual, delta          vec
	jacFlat, diagonal, ones                        vec
	jac                                            view.Matrix[float64]
	piv                                            view.Vector[int64]
	fdDelta, fdPlus, fdMinus                       vec
	fdMask                                         view.Vector[int32]
}

func newWorkspace(ctx context.Context, a *arena, p Problem, o Options, s scheme.Spec, stats *ode.Stats) (*workspace, error) {
	w := &workspace{p: p, o: o, spec: s, stats: stats, exec: a.exec, ops: vector.Float64(), ew: elementwise.Float64()}
	n := p.Initial.Len()
	allocate := func(vs ...*vec) error {
		for _, v := range vs {
			q, err := allocVector[float64](ctx, a, n)
			if err != nil {
				return err
			}
			*v = q
		}
		return nil
	}
	if err := allocate(&w.next, &w.previous); err != nil {
		return nil, err
	}
	if o.Adaptive {
		if err := allocate(&w.estimate); err != nil {
			return nil, err
		}
		if s.Table == nil || len(s.Table.Low) == 0 {
			if err := allocate(&w.coarse, &w.half); err != nil {
				return nil, err
			}
		}
	}
	if o.Adaptive || s.Table == nil {
		if err := allocate(&w.normA, &w.normB, &w.atol); err != nil {
			return nil, err
		}
		if o.AbsTolerances != nil {
			if err := write(ctx, w.atol, o.AbsTolerances); err != nil {
				return nil, err
			}
		} else if err := w.ops.Fill(ctx, w.exec, w.atol, o.AbsTol); err != nil {
			return nil, err
		}
	}
	if s.Table != nil {
		w.k = make([]vec, len(s.Table.C))
		if err := allocate(&w.stage); err != nil {
			return nil, err
		}
		for i := range w.k {
			if err := allocate(&w.k[i]); err != nil {
				return nil, err
			}
		}
		return w, nil
	}
	if err := allocate(&w.base, &w.state, &w.rhs, &w.residual, &w.trial, &w.trialResidual, &w.delta, &w.ones); err != nil {
		return nil, err
	}
	var err error
	w.jacFlat, err = allocVector[float64](ctx, a, n*n)
	if err != nil {
		return nil, err
	}
	w.jac, err = matrix(w.jacFlat, n, n)
	if err != nil {
		return nil, err
	}
	w.diagonal, err = strided(w.jacFlat, n, n+1)
	if err != nil {
		return nil, err
	}
	w.piv, err = allocVector[int64](ctx, a, n)
	if err != nil {
		return nil, err
	}
	if err = w.ops.Fill(ctx, w.exec, w.ones, 1); err != nil {
		return nil, err
	}
	if p.Jacobian == nil {
		if err = allocate(&w.rhsBase, &w.perturbed, &w.fdValues); err != nil {
			return nil, err
		}
		for _, v := range []*vec{&w.fdDelta, &w.fdPlus, &w.fdMinus} {
			*v, err = allocVector[float64](ctx, a, 1)
			if err != nil {
				return nil, err
			}
		}
		w.fdMask, err = allocVector[int32](ctx, a, 1)
		if err != nil {
			return nil, err
		}
	}
	return w, nil
}
func (w *workspace) fill(ctx context.Context, x vec, v float64) error {
	return w.ops.Fill(ctx, w.exec, x, v)
}
func (w *workspace) copy(ctx context.Context, d, x vec) error { return w.ops.Copy(ctx, w.exec, d, x) }
func (w *workspace) axpy(ctx context.Context, d, x vec, a float64) error {
	return w.ops.AXPY(ctx, w.exec, d, x, a)
}
func (w *workspace) scale(ctx context.Context, x vec, a float64) error {
	return w.ops.Scale(ctx, w.exec, x, a)
}

func (w *workspace) checkFinite(ctx context.Context, v vec) error {
	q, err := w.ops.NormInf(ctx, w.exec, v)
	if err != nil {
		return err
	}
	if !scheme.Finite(q) {
		return ode.ErrNonFinite
	}
	return nil
}
func (w *workspace) eval(ctx context.Context, t float64, y, dy vec) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !scheme.Finite(t) {
		return ode.ErrNonFinite
	}
	if err := w.checkFinite(ctx, y); err != nil {
		return err
	}
	if err := w.fill(ctx, dy, math.NaN()); err != nil {
		return err
	}
	w.stats.FunctionEvaluations++
	if err := w.p.RHS(ctx, w.exec, t, y, dy); err != nil {
		return &scheme.CallbackError{Kind: "RHS", Err: err}
	}
	return w.checkFinite(ctx, dy)
}

// weightedNorm computes the same scaled infinity norm as the native path
// without reading the full state or residual into host memory.
func (w *workspace) weightedNorm(ctx context.Context, a, b, res vec) (float64, error) {
	e := w.exec
	if err := w.ew.Abs(ctx, e, w.normA, a); err != nil {
		return 0, err
	}
	if err := w.ew.Abs(ctx, e, w.normB, b); err != nil {
		return 0, err
	}
	if err := w.ew.Maximum(ctx, e, w.normA, w.normA, w.normB); err != nil {
		return 0, err
	}
	if err := w.scale(ctx, w.normA, w.o.RelTol); err != nil {
		return 0, err
	}
	if err := w.ops.Add(ctx, e, w.normA, w.atol); err != nil {
		return 0, err
	}
	if err := w.ew.Clamp(ctx, e, w.normA, w.normA, 0, math.MaxFloat64); err != nil {
		return 0, err
	}
	if err := w.ew.Div(ctx, e, w.normB, res, w.normA); err != nil {
		return 0, err
	}
	q, err := w.ops.NormInf(ctx, e, w.normB)
	if err != nil {
		return 0, err
	}
	if !scheme.Finite(q) {
		return math.Inf(1), nil
	}
	return q, nil
}

func (w *workspace) explicit(ctx context.Context, t, t1 float64, y, out vec, estimate bool) error {
	return scheme.Explicit(ctx, w.spec.Table, t, t1, y, out, w.stage, w.k, w.estimate, estimate,
		func(c context.Context, v vec) error { return w.fill(c, v, 0) }, w.axpy, w.eval, w.checkFinite)
}
func (w *workspace) step(ctx context.Context, t, t1 float64, y, out vec, lastH float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if w.spec.Table != nil {
		return w.explicit(ctx, t, t1, y, out, false)
	}
	return w.implicit(ctx, t, t1, y, out, lastH)
}
func (w *workspace) adaptive(ctx context.Context, t, t1 float64, y vec) (float64, error) {
	err := scheme.Adaptive(ctx, w.spec, t, t1, y, w.next, w.coarse, w.half, w.estimate, w.explicit,
		func(c context.Context, t, t1 float64, y, out vec) error { return w.step(c, t, t1, y, out, 0) },
		func(c context.Context, d, a, b vec, denom float64) error {
			if err := w.ew.Sub(c, w.exec, d, a, b); err != nil {
				return err
			}
			return w.scale(c, d, 1/denom)
		})
	if err != nil {
		return 0, err
	}
	return w.weightedNorm(ctx, y, w.next, w.estimate)
}
