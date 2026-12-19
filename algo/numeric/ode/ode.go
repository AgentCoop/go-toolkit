// Package ode integrates ordinary differential equations y'=f(t,y).
//
// It implements host float64 initial-value solvers; algebraic constraints,
// singular mass matrices and circuit-specific DAE semantics belong elsewhere.
package ode

import (
	"context"
	"fmt"
	"slices"

	"go-toolkit/algo/numeric/ode/internal/scheme"
)

var (
	ErrInvalidProblem = scheme.ErrInvalidProblem
	ErrInvalidOptions = scheme.ErrInvalidOptions
	ErrNonFinite      = scheme.ErrNonFinite
	ErrStepUnderflow  = scheme.ErrStepUnderflow
	ErrMaxSteps       = scheme.ErrMaxSteps
)

// RHSFunc evaluates dy/dt at (t,y). y is read-only, dy must be completely
// filled, and neither slice may be retained. Returning an error stops Solve.
type RHSFunc func(ctx context.Context, t float64, y, dy []float64) error

// JacobianFunc fills the row-major n-by-n derivative df/dy, not the
// integration residual Jacobian. Its input is read-only; slices are borrowed.
type JacobianFunc func(ctx context.Context, t float64, y, jac []float64) error

// Problem specifies an initial-value problem. Integration can run in either
// time direction. Initial is copied; it is never modified.
type Problem struct {
	Start, End float64
	Initial    []float64
	RHS        RHSFunc
	Jacobian   JacobianFunc // optional; implicit methods otherwise use finite differences
}

// Method identifies a concrete integration formula.
type Method = scheme.Method

const (
	Euler             = scheme.Euler
	Heun              = scheme.Heun
	Midpoint          = scheme.Midpoint
	RK3               = scheme.RK3
	RK4               = scheme.RK4
	BogackiShampine23 = scheme.BogackiShampine23
	DormandPrince45   = scheme.DormandPrince45
	RK23              = scheme.RK23
	RK45              = scheme.RK45
	BackwardEuler     = scheme.BackwardEuler
	Trapezoidal       = scheme.Trapezoidal
	ImplicitMidpoint  = scheme.ImplicitMidpoint
	BDF2              = scheme.BDF2
)

// Observer reads each accepted host snapshot.
type Observer = scheme.Observer

// Options configures integration for both host and compute solvers.
type Options = scheme.Options

// Stats records the work performed by either solver.
type Stats = scheme.Stats

// Result contains the last accepted state and, unless FinalOnly is set, the
// initial and all accepted states. States are independent snapshots. On an
// integration error a nonnil Result is returned up to the last accepted step;
// invalid arguments return nil.
type Result struct {
	T      float64
	Y      []float64
	Times  []float64
	States [][]float64
	Stats  Stats
}

// Solve integrates p using the configured formula. Adaptive steps use a local
// weighted infinity-norm acceptance test. Tolerances control the local error
// estimate, not a guaranteed global solution error.
func Solve(ctx context.Context, p Problem, o Options) (*Result, error) {
	if ctx == nil || p.RHS == nil || len(p.Initial) == 0 || !scheme.Finite(p.Start) || !scheme.Finite(p.End) || !scheme.Finite(p.End-p.Start) {
		return nil, ErrInvalidProblem
	}
	for _, v := range p.Initial {
		if !scheme.Finite(v) {
			return nil, ErrInvalidProblem
		}
	}
	spec, err := scheme.Configure(&o, len(p.Initial))
	if err != nil {
		return nil, err
	}
	r := &Result{T: p.Start, Y: slices.Clone(p.Initial)}
	record := func() error {
		if !o.FinalOnly {
			r.Times = append(r.Times, r.T)
			r.States = append(r.States, slices.Clone(r.Y))
		}
		if o.Observe != nil {
			if err := o.Observe(r.T, r.Y); err != nil {
				return fmt.Errorf("ode observer: %w", err)
			}
		}
		return ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		return r, err
	}
	if err := record(); err != nil {
		return r, err
	}
	if p.Start == p.End {
		return r, nil
	}
	w := newWorkspace(p, o, spec, &r.Stats)
	attempt := func(t, target, lastH float64) (float64, error) {
		if o.Adaptive {
			return w.adaptive(ctx, t, target, r.Y)
		}
		return 0, w.step(ctx, t, target, r.Y, w.next, lastH)
	}
	accept := func(target float64) error {
		copy(w.previous, r.Y)
		copy(r.Y, w.next)
		r.T = target
		return record()
	}
	return r, scheme.Integrate(ctx, p.Start, p.End, o, spec, &r.Stats, attempt, accept)
}
