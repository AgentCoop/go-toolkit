package nonlinear

import (
	"context"
	"errors"
	"math"
	"slices"

	"go-toolkit/algo/numeric/linalg/direct"
)

type continuationCallbackError struct{ cause error }

func (e *continuationCallbackError) Error() string { return e.cause.Error() }
func (e *continuationCallbackError) Unwrap() error { return e.cause }
func markCallback(e error) error {
	if e == nil {
		return nil
	}
	return &continuationCallbackError{cause: e}
}

// ParameterFunction evaluates a residual or Jacobian at a scalar homotopy
// parameter. Continuation follows a branch, not necessarily through folds.
type ParameterFunction func(ctx context.Context, parameter float64, x, out []float64) error
type ContinuationOptions struct {
	Newton                        NewtonOptions
	InitialStep, MinStep, MaxStep float64 // positive parameter increments
	Growth, Shrink                float64 // defaults 1.5 and 0.5
	MaxAttempts                   int     // default 1000, includes the initial solve
}
type ContinuationResult struct {
	Parameter                    float64 // last successfully solved parameter
	Started, Converged           bool
	Attempts, Accepted, Rejected int
	NewtonStats
}

// Continue solves at start, then advances towards target, reducing the step
// after recoverable numerical failures. x changes only after successful
// stages; cancellation and nonnumerical callback errors stop immediately.
func Continue(ctx context.Context, x []float64, start, target float64, f, j ParameterFunction, norm Norm, o ContinuationOptions) (ContinuationResult, error) {
	out := ContinuationResult{Parameter: start}
	if ctx == nil || len(x) == 0 || f == nil || !finite(start) || !finite(target) {
		return out, ErrInvalidOptions
	}
	if err := defaults(&o.Newton); err != nil {
		return out, err
	}
	span := math.Abs(target - start)
	if !finite(span) {
		return out, ErrInvalidOptions
	}
	if o.InitialStep == 0 {
		o.InitialStep = max(span/10, math.SmallestNonzeroFloat64)
	}
	if o.MinStep == 0 {
		o.MinStep = max(o.InitialStep*1e-6, math.SmallestNonzeroFloat64)
	}
	if o.MaxStep == 0 {
		o.MaxStep = max(span, o.InitialStep)
	}
	if o.Growth == 0 {
		o.Growth = 1.5
	}
	if o.Shrink == 0 {
		o.Shrink = .5
	}
	if o.MaxAttempts == 0 {
		o.MaxAttempts = 1000
	}
	if !finite(o.InitialStep) || !finite(o.MinStep) || !finite(o.MaxStep) || !finite(o.Growth) || !finite(o.Shrink) || o.MinStep <= 0 || o.InitialStep < o.MinStep || o.InitialStep > o.MaxStep || o.Growth <= 1 || o.Shrink <= 0 || o.Shrink >= 1 || o.MaxAttempts < 1 {
		return out, ErrInvalidOptions
	}
	var w NewtonWorkspace
	candidate := slices.Clone(x)
	solve := func(p float64) error {
		out.Attempts++
		copy(candidate, x)
		rf := func(c context.Context, y, r []float64) error { return markCallback(f(c, p, y, r)) }
		var jf Function
		if j != nil {
			jf = func(c context.Context, y, a []float64) error { return markCallback(j(c, p, y, a)) }
		}
		s, e := w.Solve(ctx, candidate, rf, jf, norm, o.Newton)
		out.Iterations += s.Iterations
		out.LinearSolves += s.LinearSolves
		out.Backtracks += s.Backtracks
		out.LimitedSteps += s.LimitedSteps
		if e == nil {
			copy(x, candidate)
			out.Parameter = p
			out.Accepted++
		} else {
			out.Rejected++
		}
		return e
	}
	if err := solve(start); err != nil {
		return out, err
	}
	out.Started = true
	step := o.InitialStep
	for out.Parameter != target {
		if err := ctx.Err(); err != nil {
			return out, err
		}
		if out.Attempts >= o.MaxAttempts {
			return out, ErrNoConvergence
		}
		remaining := math.Abs(target - out.Parameter)
		next := target
		if step < remaining {
			next = out.Parameter + math.Copysign(step, target-out.Parameter)
		}
		if next == out.Parameter {
			return out, ErrNoConvergence
		}
		err := solve(next)
		if err == nil {
			step = min(o.MaxStep, step*o.Growth)
			continue
		}
		// A wrapped callback error is not retried just because its cause happens
		// to be numerical; only solver failures are accepted here.
		var callback *continuationCallbackError
		if errors.As(err, &callback) {
			return out, err
		}
		if err != ErrNoConvergence && err != ErrNonFinite && !errors.Is(err, direct.ErrSingular) {
			return out, err
		}
		step = min(step, remaining) * o.Shrink
		if step < o.MinStep {
			return out, err
		}
	}
	out.Converged = true
	return out, nil
}
