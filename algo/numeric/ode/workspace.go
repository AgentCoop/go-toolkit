package ode

import (
	"context"
	"math"

	"go-toolkit/algo/numeric/differentiation"
	"go-toolkit/algo/numeric/nonlinear"
	"go-toolkit/algo/numeric/ode/internal/scheme"
)

type workspace struct {
	p                                   Problem
	o                                   Options
	spec                                scheme.Spec
	stats                               *Stats
	next, previous, coarse, half, error []float64
	stage                               []float64
	k                                   [][]float64
	base, state, rhs, rhsBase           []float64
	newton                              nonlinear.NewtonWorkspace
	diff                                differentiation.JacobianWorkspace
}

func newWorkspace(p Problem, o Options, spec scheme.Spec, stats *Stats) *workspace {
	n := len(p.Initial)
	vec := func() []float64 { return make([]float64, n) }
	w := &workspace{p: p, o: o, spec: spec, stats: stats, next: vec(), previous: vec()}
	if o.Adaptive {
		w.error = vec()
		if spec.Table == nil || len(spec.Table.Low) == 0 {
			w.coarse = vec()
			w.half = vec()
		}
	}
	if spec.Table != nil {
		w.stage = vec()
		for range spec.Table.C {
			w.k = append(w.k, vec())
		}
	} else {
		w.base = vec()
		w.state = vec()
		w.rhs = vec()
		w.rhsBase = vec()
	}
	return w
}
func (w *workspace) eval(ctx context.Context, t float64, y, out []float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !scheme.Finite(t) {
		return ErrNonFinite
	}
	for _, v := range y {
		if !scheme.Finite(v) {
			return ErrNonFinite
		}
	}
	for i := range out {
		out[i] = math.NaN()
	}
	w.stats.FunctionEvaluations++
	if err := w.p.RHS(ctx, t, y, out); err != nil {
		return &scheme.CallbackError{Kind: "RHS", Err: err}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	for _, v := range out {
		if !scheme.Finite(v) {
			return ErrNonFinite
		}
	}
	return nil
}
func (w *workspace) weightedNorm(a, b, v []float64) float64 {
	q := 0.0
	for i, e := range v {
		if !scheme.Finite(e) {
			return math.Inf(1)
		}
		atol := w.o.AbsTol
		if w.o.AbsTolerances != nil {
			atol = w.o.AbsTolerances[i]
		}
		scale := atol + w.o.RelTol*max(math.Abs(a[i]), math.Abs(b[i]))
		if math.IsInf(scale, 1) {
			scale = math.MaxFloat64
		}
		q = max(q, math.Abs(e)/scale)
	}
	return q
}
