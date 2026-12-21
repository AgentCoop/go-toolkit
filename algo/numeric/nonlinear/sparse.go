package nonlinear

import (
	"context"
	"fmt"
	"math"
	"slices"

	"go-toolkit/algo/numeric/internal/newton"
	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/linalg/ordering"
	"go-toolkit/ds/matrix/sparse/csc"
)

// SparseFunction evaluates the residual and its CSC Jacobian together.
// x is read-only. The callback must fill every output slot and retain none.
type SparseFunction func(ctx context.Context, x, residual, jacobian []float64) error

// SparseNorm computes a nonnegative scaled residual norm; the current
// Jacobian can be used to calculate row scales. All arguments are read-only.
type SparseNorm func(x, residual, jacobian []float64) float64

// SparseLinearSolveFunc solves the supplied CSC system, returning a fresh x.
// The value and RHS slices are read-only and must not be retained.
type SparseLinearSolveFunc func(context.Context, *csc.Pattern, []float64, []float64) ([]float64, error)
type SparseNewtonOptions struct {
	Tolerance                                   float64
	MinIterations, MaxIterations, MaxBacktracks int
	LinearSolve                                 SparseLinearSolveFunc
	// Symbolic is an optional preanalyzed plan of the exact supplied pattern.
	// Numerical factors are rebuilt at each Newton step. The plan can be reused
	// across independent Solve calls; it cannot be combined with LinearSolve.
	Symbolic *ordering.Plan
	// FactorOptions controls the built-in sparse factor (not custom LinearSolve).
	FactorOptions direct.SparseOptions
	// AcceptTransition optionally allows nonmonotone finite trials crossing a
	// discontinuity. Called only after ordinary descent fails. The caller must
	// bound exceptional acceptance; residual convergence is still required.
	AcceptTransition func(current, trial []float64) bool
	// StepLimit optionally bounds the initial line-search fraction in (0,1].
	// It receives read-only current iterate and unscaled Newton correction.
	StepLimit func(current, correction []float64) float64
}

// SparseWorkspace reuses only O(n+nnz) numerical work arrays. It is local to
// one solver/session and must not be used concurrently.
type SparseWorkspace struct{ r, j, trial, rt, jt, delta, rhs []float64 }

func (w *SparseWorkspace) Solve(ctx context.Context, p *csc.Pattern, x []float64, system SparseFunction, norm SparseNorm, o SparseNewtonOptions) (NewtonStats, error) {
	var stats NewtonStats
	if ctx == nil || p == nil || p.Rows() != p.Cols() || len(x) != p.Rows() || system == nil {
		return stats, ErrInvalidOptions
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-10
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 20
	}
	if o.MaxBacktracks == 0 {
		o.MaxBacktracks = 8
	}
	if !finite(o.Tolerance) || o.Tolerance <= 0 || o.MaxIterations < 1 || o.MaxBacktracks < 0 || o.MinIterations < 0 || o.MinIterations > o.MaxIterations {
		return stats, ErrInvalidOptions
	}
	if err := ctx.Err(); err != nil {
		return stats, err
	}
	if norm == nil {
		norm = func(_, r, _ []float64) float64 {
			v := 0.
			for _, x := range r {
				v = max(v, math.Abs(x))
			}
			return v
		}
	}
	if o.Symbolic != nil && (o.LinearSolve != nil || o.Symbolic.Source() != p) || o.FactorOptions.MaxEntries < 0 || o.LinearSolve != nil && o.FactorOptions.MaxEntries != 0 {
		return stats, ErrInvalidOptions
	}
	if o.LinearSolve == nil {
		if o.Symbolic != nil {
			o.LinearSolve = func(ctx context.Context, _ *csc.Pattern, a, b []float64) ([]float64, error) {
				return direct.SolveSparseAnalyzed(ctx, o.Symbolic, a, b, o.FactorOptions)
			}
		} else {
			o.LinearSolve = func(ctx context.Context, p *csc.Pattern, a, b []float64) ([]float64, error) {
				return direct.SolveSparse(ctx, p, a, b, o.FactorOptions)
			}
		}
	}
	grow := func(s []float64, n int) []float64 { return slices.Grow(s[:0], n)[:n] }
	n, m := p.Rows(), p.NNZ()
	w.r = grow(w.r, n)
	w.j = grow(w.j, m)
	w.trial = grow(w.trial, n)
	w.rt = grow(w.rt, n)
	w.jt = grow(w.jt, m)
	w.delta = grow(w.delta, n)
	w.rhs = grow(w.rhs, n)
	evaluate := func(y, r, j []float64) (float64, error) {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		for _, v := range y {
			if !finite(v) {
				return 0, ErrNonFinite
			}
		}
		for i := range r {
			r[i] = math.NaN()
		}
		for i := range j {
			j[i] = math.NaN()
		}
		if err := system(ctx, y, r, j); err != nil {
			return 0, err
		}
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		for _, v := range r {
			if !finite(v) {
				return 0, ErrNonFinite
			}
		}
		for _, v := range j {
			if !finite(v) {
				return 0, ErrNonFinite
			}
		}
		q := norm(y, r, j)
		if !finite(q) || q < 0 {
			return 0, ErrNonFinite
		}
		return q, nil
	}
	current := func() (float64, error) { return evaluate(x, w.r, w.j) }
	correction := func() error {
		for i, v := range w.r {
			w.rhs[i] = -v
		}
		stats.LinearSolves++
		d, err := o.LinearSolve(ctx, p, w.j, w.rhs)
		if err != nil {
			return fmt.Errorf("Newton sparse linear solve: %w", err)
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if len(d) != n {
			return direct.ErrDimension
		}
		for _, v := range d {
			if !finite(v) {
				return ErrNonFinite
			}
		}
		copy(w.delta, d)
		return nil
	}
	trial := func(lambda float64) (float64, error) {
		for i, v := range x {
			w.trial[i] = v + lambda*w.delta[i]
		}
		return evaluate(w.trial, w.rt, w.jt)
	}
	accept := func() error { copy(x, w.trial); w.r, w.rt = w.rt, w.r; w.j, w.jt = w.jt, w.j; return nil }
	var transition func() bool
	if o.AcceptTransition != nil {
		transition = func() bool { return o.AcceptTransition(x, w.trial) }
	}
	var limit func() float64
	if o.StepLimit != nil {
		limit = func() float64 { return o.StepLimit(x, w.delta) }
	}
	err := newton.Iterate(ctx, newton.Limits{Tolerance: o.Tolerance, MinIterations: o.MinIterations, MaxIterations: o.MaxIterations, MaxBacktracks: o.MaxBacktracks, AcceptTransition: transition, StepLimit: limit}, &stats, current, correction, trial, accept)
	return stats, err
}
