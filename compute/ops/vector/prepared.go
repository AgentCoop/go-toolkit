package vector

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
)

// PreparedAXPY binds immutable views and an already-resolved kernel to one
// execution. The coefficient remains a per-call argument. Buffer liveness
// is still checked on every invocation; preparation does not extend lifetime.
type PreparedAXPY[T Number] struct {
	e     *compute.Execution
	y, x  view.Vector[T]
	sync  AXPYKernel[T]
	async AXPYKernel[T]
}

func (o Operations[T]) PrepareAXPY(ctx context.Context, e *compute.Execution, y, x view.Vector[T]) (*PreparedAXPY[T], error) {
	if err := validate(ctx, e, true, y, x); err != nil {
		return nil, err
	}
	a, b := vectorOperand(y), vectorOperand(x)
	f, err := compute.ResolveVector(e, o.AXPYOp, a, b)
	if err != nil {
		return nil, err
	}
	// Asynchronous support is optional for custom kernel providers.
	g, _ := compute.ResolveVector(e, o.AXPYAsyncOp, a, b)
	return &PreparedAXPY[T]{e: e, y: y, x: x, sync: f, async: g}, nil
}
func (p *PreparedAXPY[T]) Run(ctx context.Context, alpha T) error {
	if p == nil || p.e == nil {
		return compute.ErrInvalidExecution
	}
	if err := validatePrepared(ctx, p.e, p.y, p.x); err != nil {
		return err
	}
	return p.e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return p.sync(c, k, p.y, p.x, alpha) })
}
func (p *PreparedAXPY[T]) Submit(ctx context.Context, s *compute.Stream, alpha T) error {
	if p == nil || !preparedStream(p.e, s) {
		return compute.ErrInvalidExecution
	}
	if p.async == nil {
		return dispatch.ErrUnsupportedKernel
	}
	if err := validatePrepared(ctx, p.e, p.y, p.x); err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return p.async(c, k, p.y, p.x, alpha) })
}

// PreparedScale binds a reusable scaling kernel and view.
type PreparedScale[T Number] struct {
	e           *compute.Execution
	x           view.Vector[T]
	sync, async ScaleKernel[T]
}

func (o Operations[T]) PrepareScale(ctx context.Context, e *compute.Execution, x view.Vector[T]) (*PreparedScale[T], error) {
	if err := validate(ctx, e, true, x); err != nil {
		return nil, err
	}
	a := vectorOperand(x)
	f, err := compute.ResolveVector(e, o.ScaleOp, a)
	if err != nil {
		return nil, err
	}
	g, _ := compute.ResolveVector(e, o.ScaleAsyncOp, a)
	return &PreparedScale[T]{e: e, x: x, sync: f, async: g}, nil
}
func (p *PreparedScale[T]) Run(ctx context.Context, alpha T) error {
	if p == nil || p.e == nil {
		return compute.ErrInvalidExecution
	}
	if err := validatePrepared(ctx, p.e, p.x); err != nil {
		return err
	}
	return p.e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return p.sync(c, k, p.x, alpha) })
}
func (p *PreparedScale[T]) Submit(ctx context.Context, s *compute.Stream, alpha T) error {
	if p == nil || !preparedStream(p.e, s) {
		return compute.ErrInvalidExecution
	}
	if p.async == nil {
		return dispatch.ErrUnsupportedKernel
	}
	if err := validatePrepared(ctx, p.e, p.x); err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return p.async(c, k, p.x, alpha) })
}
