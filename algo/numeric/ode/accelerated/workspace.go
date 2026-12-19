package accelerated

import (
	"context"
	"errors"
	"math"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/algo/numeric/ode/internal/scheme"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type vec = view.Vector[float64]

// A physical region plus logical traversal identifies the immutable view.
type vectorKey struct {
	region            view.Region
	n, stride, offset int
}

type combinationKey struct {
	dst   vectorKey
	xs    [vector.MaxCombinationTerms]vectorKey
	count int
}

func keyOf(v vec) vectorKey { return vectorKey{v.Region(), v.Len(), v.Stride(), v.Offset()} }

type workspace struct {
	p                                      Problem
	o                                      Options
	spec                                   scheme.Spec
	stats                                  *ode.Stats
	exec                                   *compute.Execution
	stream                                 *compute.Stream
	flags                                  view.Vector[int64]
	flagSlots                              []view.Vector[int64]
	flagValues                             []int64
	fsal, reuseFirst                       bool
	ops                                    vector.Operations[float64]
	ew                                     elementwise.Operations[float64]
	next, previous, coarse, half, estimate vec
	stage                                  vec
	k                                      []vec
	normA, normB, atol                     vec
	weightedFused                          bool
	finite                                 map[vectorKey]*reduction.PreparedAllFinite[float64]
	fills                                  map[vectorKey]*vector.PreparedFill[float64]
	combinations                           map[combinationKey]*vector.PreparedCombination[float64]

	base, state, rhs, rhsBase, perturbed, fdValues vec
	residual, trial, trialResidual, delta          vec
	jacFlat, diagonal, ones                        vec
	jac                                            view.Matrix[float64]
	piv                                            view.Vector[int64]
	fdDelta, fdPlus, fdMinus                       vec
	fdMask                                         view.Vector[int32]
}

func newWorkspace(ctx context.Context, a *arena, p Problem, o Options, s scheme.Spec, stats *ode.Stats) (*workspace, error) {
	w := &workspace{p: p, o: o, spec: s, stats: stats, exec: a.exec, ops: vector.Float64(), ew: elementwise.Float64(), finite: make(map[vectorKey]*reduction.PreparedAllFinite[float64]), fills: make(map[vectorKey]*vector.PreparedFill[float64])}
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
		if err := allocate(&w.atol); err != nil {
			return nil, err
		}
		// All state, residual and tolerance vectors used by weightedNorm
		// have the same contiguous shape; the probe is metadata-only.
		var err error
		w.weightedFused, err = reduction.Float64().SupportsWeightedErrorNorm(ctx, w.exec, w.next, w.previous, w.atol, w.atol, o.RelTol)
		if err != nil {
			return nil, err
		}
		if !w.weightedFused {
			if err := allocate(&w.normA, &w.normB); err != nil {
				return nil, err
			}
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
		if p.AsyncRHS != nil {
			if err := w.initAsync(ctx, a); err != nil {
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
	key := keyOf(x)
	p, ok := w.fills[key]
	if !ok {
		var err error
		p, err = w.ops.PrepareFill(ctx, w.exec, x)
		if err != nil {
			return err
		}
		w.fills[key] = p
	}
	return p.Run(ctx, v)
}
func (w *workspace) copy(ctx context.Context, d, x vec) error { return w.ops.Copy(ctx, w.exec, d, x) }
func (w *workspace) axpy(ctx context.Context, d, x vec, a float64) error {
	return w.ops.AXPY(ctx, w.exec, d, x, a)
}
func (w *workspace) scale(ctx context.Context, x vec, a float64) error {
	return w.ops.Scale(ctx, w.exec, x, a)
}

func (w *workspace) checkFinite(ctx context.Context, v vec) error {
	key := keyOf(v)
	p, ok := w.finite[key]
	if !ok {
		var err error
		p, err = reduction.Float64().PrepareAllFinite(ctx, w.exec, v)
		if err != nil && !errors.Is(err, compute.ErrUnsupportedKernel) {
			return err
		}
		w.finite[key] = p
	}
	if p != nil {
		ok, err := p.Run(ctx)
		if err != nil {
			return err
		}
		if !ok {
			return ode.ErrNonFinite
		}
		return nil
	}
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
	if w.weightedFused {
		return reduction.Float64().WeightedErrorNorm(ctx, w.exec, a, b, res, w.atol, w.o.RelTol)
	}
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

func (w *workspace) combine(ctx context.Context, d vec, inputs []vec, weights, subtract []float64, h float64, base vec, addBase bool) error {
	var xs [vector.MaxCombinationTerms]vec
	var cs [vector.MaxCombinationTerms]float64
	// Tableau bounds are small today; retain the reference implementation
	// for a future larger tableau or a custom provider without fused support.
	if len(weights)+1 <= len(xs) {
		n := 0
		for i, b := range weights {
			if subtract != nil {
				b -= subtract[i]
			}
			if b != 0 {
				xs[n] = inputs[i]
				cs[n] = h * b
				n++
			}
		}
		if addBase {
			xs[n] = base
			cs[n] = 1
			n++
		}
		key := combinationKey{dst: keyOf(d), count: n}
		for i := 0; i < n; i++ {
			key.xs[i] = keyOf(xs[i])
		}
		if w.combinations == nil {
			w.combinations = make(map[combinationKey]*vector.PreparedCombination[float64])
		}
		p, known := w.combinations[key]
		if !known {
			var err error
			p, err = w.ops.PrepareLinearCombination(ctx, w.exec, d, xs[:n])
			if err != nil && !errors.Is(err, compute.ErrUnsupportedKernel) {
				return err
			}
			// Cache both available bindings and missing kernels. Only a
			// preparation miss permits the composed same-device fallback.
			w.combinations[key] = p
		}
		if p != nil {
			return p.Run(ctx, cs[:n])
		}
	}
	if err := w.fill(ctx, d, 0); err != nil {
		return err
	}
	for i, b := range weights {
		if subtract != nil {
			b -= subtract[i]
		}
		if b != 0 {
			if err := w.axpy(ctx, d, inputs[i], h*b); err != nil {
				return err
			}
		}
	}
	if addBase {
		return w.axpy(ctx, d, base, 1)
	}
	return nil
}
func (w *workspace) explicit(ctx context.Context, t, t1 float64, y, out vec, estimate bool) error {
	if w.stream != nil {
		return w.explicitAsync(ctx, t, t1, y, out, estimate)
	}
	return scheme.ExplicitCombined(ctx, w.spec.Table, t, t1, y, out, w.stage, w.k, w.estimate, estimate, w.combine, w.eval, w.checkFinite)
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
