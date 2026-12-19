package accelerated

import (
	"context"
	"errors"
	"math"

	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/ode/internal/scheme"
	"go-toolkit/compute"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/lapack"
	"go-toolkit/compute/view"
)

// LinearSolver adapts compute LAPACK to the native nonlinear solver's
// in-place host-slice contract. It borrows CPU data without copying, or
// reuses CUDA staging buffers with explicit upload/download per solve.
// It is dimension-specific, not safe for concurrent calls, and must be closed.
type LinearSolver struct {
	arena  *arena
	n      int
	piv    view.Vector[int64]
	a, b   vec
	closed bool
}

// NewLinearSolver creates a reusable adapter. Assign solver.Solve to
// ode.Options.Newton.LinearSolve for the hybrid execution mode.
func NewLinearSolver(ctx context.Context, e *compute.Execution, n int) (*LinearSolver, error) {
	if ctx == nil || e == nil || e.Device() == nil || n < 1 || n > math.MaxInt/n {
		return nil, direct.ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	a := &arena{exec: e}
	s := &LinearSolver{arena: a, n: n}
	var err error
	s.piv, err = allocVector[int64](ctx, a, n)
	if err == nil && e.Device().ID().Kind != device.KindCPU {
		s.a, err = allocVector[float64](ctx, a, n*n)
		if err == nil {
			s.b, err = allocVector[float64](ctx, a, n)
		}
	}
	if err != nil {
		return nil, errors.Join(err, a.closeExcept(nil))
	}
	return s, nil
}

func (s *LinearSolver) Close() error {
	if s == nil || s.closed {
		return nil
	}
	s.closed = true
	return s.arena.closeExcept(nil)
}

// Solve overwrites b with the solution. A may be overwritten on CPU;
// CUDA leaves the caller's A intact. No implicit host fallback is used.
func (s *LinearSolver) Solve(ctx context.Context, n int, a, b []float64) error {
	if s == nil || s.closed || ctx == nil || s.n != n || len(a) != n*n || len(b) != n {
		return direct.ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	for _, v := range a {
		if !scheme.Finite(v) {
			return direct.ErrNonFinite
		}
	}
	for _, v := range b {
		if !scheme.Finite(v) {
			return direct.ErrNonFinite
		}
	}
	e := s.arena.exec
	var av, bv view.Matrix[float64]
	var err error
	gpu := e.Device().ID().Kind != device.KindCPU
	if !gpu {
		av, err = view.NewMatrix(e.Device(), a, n, n)
		if err != nil {
			return err
		}
		bv, err = view.NewMatrix(e.Device(), b, n, 1)
		if err != nil {
			return err
		}
	} else {
		av, err = matrix(s.a, n, n)
		if err != nil {
			return err
		}
		bv, err = s.b.AsColumnMatrix()
		if err != nil {
			return err
		}
		if err := write(ctx, s.a, a); err != nil {
			return err
		}
		if err := write(ctx, s.b, b); err != nil {
			return err
		}
	}
	if err := lapack.Float64().GESV(ctx, e, av, bv, s.piv); err != nil {
		return linearError(err)
	}
	if gpu {
		if err := read(ctx, s.b, b); err != nil {
			return err
		}
	}
	for _, v := range b {
		if !scheme.Finite(v) {
			return direct.ErrNonFinite
		}
	}
	return nil
}
