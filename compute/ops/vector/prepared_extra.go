package vector

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
)

// Prepared operands were checked for shape and aliases at construction.
// Their immutable metadata cannot change, but device/buffer liveness can.
func validatePrepared[T Number](ctx context.Context, e *compute.Execution, v view.Vector[T], others ...view.Vector[T]) error {
	if ctx == nil {
		return compute.ErrInvalidContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if e == nil || e.Device() == nil {
		return compute.ErrInvalidExecution
	}
	if err := v.ValidateFor(e); err != nil {
		return err
	}
	for _, x := range others {
		if err := x.ValidateFor(e); err != nil {
			return err
		}
	}
	return nil
}
func preparedStream(e *compute.Execution, s *compute.Stream) bool {
	return e != nil && s.Execution() != nil && s.Device() == e.Device() && s.Execution().Options() == e.Options()
}

// PreparedFill binds an output view and reusable fill kernel.
type PreparedFill[T Number] struct{ prepared PreparedScale[T] }

func (o Operations[T]) PrepareFill(ctx context.Context, e *compute.Execution, x view.Vector[T]) (*PreparedFill[T], error) {
	if err := validate(ctx, e, true, x); err != nil {
		return nil, err
	}
	f, err := compute.ResolveVector(e, o.FillOp, vectorOperand(x))
	if err != nil {
		return nil, err
	}
	g, _ := compute.ResolveVector(e, o.FillAsyncOp, vectorOperand(x))
	return &PreparedFill[T]{PreparedScale[T]{e: e, x: x, sync: f, async: g}}, nil
}
func (p *PreparedFill[T]) Run(ctx context.Context, value T) error {
	if p == nil {
		return compute.ErrInvalidExecution
	}
	return p.prepared.Run(ctx, value)
}
func (p *PreparedFill[T]) Submit(ctx context.Context, s *compute.Stream, value T) error {
	if p == nil {
		return compute.ErrInvalidExecution
	}
	return p.prepared.Submit(ctx, s, value)
}

// PreparedCopy binds two live views and reusable copy kernels.
type PreparedCopy[T Number] struct {
	e           *compute.Execution
	dst, src    view.Vector[T]
	sync, async CopyKernel[T]
}

func (o Operations[T]) PrepareCopy(ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) (*PreparedCopy[T], error) {
	if err := validate(ctx, e, true, dst, src); err != nil {
		return nil, err
	}
	a, b := vectorOperand(dst), vectorOperand(src)
	f, err := compute.ResolveVector(e, o.CopyOp, a, b)
	if err != nil {
		return nil, err
	}
	g, _ := compute.ResolveVector(e, o.CopyAsyncOp, a, b)
	return &PreparedCopy[T]{e, dst, src, f, g}, nil
}
func (p *PreparedCopy[T]) Run(ctx context.Context) error {
	if p == nil || p.e == nil {
		return compute.ErrInvalidExecution
	}
	if err := validatePrepared(ctx, p.e, p.dst, p.src); err != nil {
		return err
	}
	return p.e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return p.sync(c, k, p.dst, p.src) })
}
func (p *PreparedCopy[T]) Submit(ctx context.Context, s *compute.Stream) error {
	if p == nil || !preparedStream(p.e, s) {
		return compute.ErrInvalidExecution
	}
	if p.async == nil {
		return dispatch.ErrUnsupportedKernel
	}
	if err := validatePrepared(ctx, p.e, p.dst, p.src); err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return p.async(c, k, p.dst, p.src) })
}
