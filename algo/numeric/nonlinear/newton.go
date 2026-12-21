// Package nonlinear contains numerical nonlinear-system solvers.
package nonlinear

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"go-toolkit/algo/numeric/differentiation"
	"go-toolkit/algo/numeric/internal/newton"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/direct"
)

var (
	ErrInvalidOptions = errors.New("nonlinear: invalid Newton problem or options")
	ErrNonFinite      = newton.ErrNonFinite
	ErrNoConvergence  = newton.ErrNoConvergence
)

// Function evaluates a residual or fills a row-major Jacobian (square for Newton, rectangular for LM).
// x is read-only and neither slice may be retained.
type Function func(ctx context.Context, x, out []float64) error

// Norm computes a nonnegative residual norm using the current iterate.
// A nil Norm selects the infinity norm.
type Norm func(x, residual []float64) float64

type NewtonOptions struct {
	Tolerance     float64 // absolute tolerance in the supplied norm; default 1e-10
	MinIterations int
	MaxIterations int                    // default 20
	MaxBacktracks int                    // default 8 halvings
	LinearSolve   direct.LinearSolveFunc // default dense pivoting
	// StepLimit optionally bounds the initial line-search fraction in (0,1].
	StepLimit func(current, correction []float64) float64
	// AcceptTransition allows exceptional finite trials when ordinary descent
	// fails. Callers must bound such exceptions; residual convergence is required.
	AcceptTransition func(current, trial []float64) bool
}
type NewtonStats = newton.Stats

type dampedWorkspace struct{ residual, delta, trial, trialResidual []float64 }

func defaults(o *NewtonOptions) error {
	if o.Tolerance == 0 {
		o.Tolerance = 1e-10
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 20
	}
	if o.MaxBacktracks == 0 {
		o.MaxBacktracks = 8
	}
	if !finite(o.Tolerance) || o.Tolerance <= 0 || o.MaxIterations < 1 || o.MinIterations < 0 || o.MinIterations > o.MaxIterations || o.MaxBacktracks < 0 {
		return ErrInvalidOptions
	}
	return nil
}
func grow(s []float64, n int) []float64 { return slices.Grow(s[:0], n)[:n] }
func evaluate(ctx context.Context, f Function, x, out []float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !num.AllFinite(x) {
		return ErrNonFinite
	}
	for i := range out {
		out[i] = math.NaN()
	}
	if err := f(ctx, x, out); err != nil {
		return fmt.Errorf("nonlinear callback: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !num.AllFinite(out) {
		return ErrNonFinite
	}
	return nil
}
func infinityNorm(_, r []float64) float64 {
	v := 0.0
	for _, a := range r {
		v = max(v, math.Abs(a))
	}
	return v
}

// run provides identical acceptance semantics to dense, Broyden and
// matrix-free solvers. Correction fills delta; update sees accepted trials.
func (w *dampedWorkspace) run(ctx context.Context, x []float64, residual Function, norm Norm, o NewtonOptions, stats *NewtonStats, correction func() error, update func()) error {
	if ctx == nil || residual == nil || len(x) == 0 {
		return ErrInvalidOptions
	}
	if err := defaults(&o); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if norm == nil {
		norm = infinityNorm
	}
	n := len(x)
	w.residual = grow(w.residual, n)
	w.delta = grow(w.delta, n)
	w.trial = grow(w.trial, n)
	w.trialResidual = grow(w.trialResidual, n)
	eval := func(y, r []float64) (float64, error) {
		if err := evaluate(ctx, residual, y, r); err != nil {
			return 0, err
		}
		q := norm(y, r)
		if !finite(q) || q < 0 {
			return 0, ErrNonFinite
		}
		return q, nil
	}
	current := func() (float64, error) { return eval(x, w.residual) }
	step := func() error {
		if err := correction(); err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if !num.AllFinite(w.delta) {
			return ErrNonFinite
		}
		return nil
	}
	trial := func(lambda float64) (float64, error) {
		for i, v := range x {
			w.trial[i] = v + lambda*w.delta[i]
		}
		return eval(w.trial, w.trialResidual)
	}
	accept := func() error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if update != nil {
			update()
		}
		copy(x, w.trial)
		copy(w.residual, w.trialResidual)
		return nil
	}
	limits := newton.Limits{Tolerance: o.Tolerance, MinIterations: o.MinIterations, MaxIterations: o.MaxIterations, MaxBacktracks: o.MaxBacktracks}
	if o.StepLimit != nil {
		limits.StepLimit = func() float64 { return o.StepLimit(x, w.delta) }
	}
	if o.AcceptTransition != nil {
		limits.AcceptTransition = func() bool { return o.AcceptTransition(x, w.trial) }
	}
	return newton.Iterate(ctx, limits, stats, current, step, trial, accept)
}

// NewtonWorkspace owns reusable dense work buffers. Its zero value is usable;
// it is not safe for concurrent calls. On failure x is the last accepted iterate.
type NewtonWorkspace struct {
	work dampedWorkspace
	jac  []float64
	fd   differentiation.JacobianWorkspace
}

// Solve performs damped Newton. A nil Jacobian selects forward finite
// differences. Supplying an analytic Jacobian remains preferable.
func (w *NewtonWorkspace) Solve(ctx context.Context, x []float64, residual, jacobian Function, norm Norm, o NewtonOptions) (NewtonStats, error) {
	var stats NewtonStats
	n := len(x)
	if ctx == nil || residual == nil || n == 0 || n > math.MaxInt/n {
		return stats, ErrInvalidOptions
	}
	if err := defaults(&o); err != nil {
		return stats, err
	}
	if err := ctx.Err(); err != nil {
		return stats, err
	}
	if o.LinearSolve == nil {
		o.LinearSolve = direct.SolveInPlace
	}
	w.jac = grow(w.jac, n*n)
	correction := func() error {
		if jacobian == nil {
			if err := w.fd.Forward(ctx, differentiation.Function(residual), x, w.work.residual, w.jac); err != nil {
				return fmt.Errorf("Newton finite differences: %w", err)
			}
		} else if err := evaluate(ctx, jacobian, x, w.jac); err != nil {
			return err
		}
		for i, v := range w.work.residual {
			w.work.delta[i] = -v
		}
		stats.LinearSolves++
		if err := o.LinearSolve(ctx, n, w.jac, w.work.delta); err != nil {
			return fmt.Errorf("Newton linear solve: %w", err)
		}
		return nil
	}
	err := w.work.run(ctx, x, residual, norm, o, &stats, correction, nil)
	return stats, err
}
func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
