// Package newton contains the storage-independent damped Newton loop.
package newton

import (
	"context"
	"errors"
	"math"
)

var (
	ErrNonFinite     = errors.New("nonlinear: nonfinite residual or iterate")
	ErrNoConvergence = errors.New("nonlinear: Newton iteration did not converge")
)

type Limits struct {
	Tolerance                                   float64
	MinIterations, MaxIterations, MaxBacktracks int
	AcceptTransition                            func() bool
	StepLimit                                   func() float64
}
type Stats struct{ Iterations, LinearSolves, Backtracks, LimitedSteps int }

// Iterate delegates residual evaluation, correction solves and trial updates
// to the storage implementation. Only evaluation norms cross the interface.
// The correction callback counts linear solves when one is actually issued.
func Iterate(ctx context.Context, o Limits, stats *Stats, current func() (float64, error), correction func() error, trial func(float64) (float64, error), accept func() error) error {
	if o.MaxIterations == 0 {
		o.MaxIterations = 20
	}
	if o.MaxBacktracks == 0 {
		o.MaxBacktracks = 8
	}
	validate := func(q float64, err error) (float64, error) {
		if err != nil {
			return 0, err
		}
		if math.IsNaN(q) || math.IsInf(q, 0) || q < 0 {
			return 0, ErrNonFinite
		}
		return q, nil
	}
	rnorm, err := validate(current())
	if err != nil {
		return err
	}
	for rnorm > o.Tolerance || (rnorm > 0 && stats.Iterations < o.MinIterations) {
		if stats.Iterations >= o.MaxIterations {
			return ErrNoConvergence
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := correction(); err != nil {
			return err
		}
		lambda := 1.0
		if o.StepLimit != nil {
			lambda = o.StepLimit()
			if math.IsNaN(lambda) || math.IsInf(lambda, 0) || lambda <= 0 || lambda > 1 {
				return ErrNonFinite
			}
			if lambda < 1 {
				stats.LimitedSteps++
			}
		}
		accepted := false
		for bt := 0; ; bt++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			q, err := validate(trial(lambda))
			// Only the numerical sentinel itself indicates a recoverable trial.
			// Callback failures are wrapped and always propagate.
			if err != nil && err != ErrNonFinite {
				return err
			}
			if err == nil && (q <= o.Tolerance || q < rnorm*(1-1e-4*lambda) || (o.AcceptTransition != nil && o.AcceptTransition())) {
				if err := accept(); err != nil {
					return err
				}
				rnorm = q
				accepted = true
				break
			}
			if bt == o.MaxBacktracks || lambda*.5 == 0 {
				break
			}
			stats.Backtracks++
			lambda *= .5
		}
		stats.Iterations++
		if !accepted {
			return ErrNoConvergence
		}
	}
	return nil
}
