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
	info := e.Device().Info()
	det := e.Options().Deterministic
	a, b := vectorOperand(y), vectorOperand(x)
	f, err := dispatch.ResolveVector(e.Dispatcher(), o.AXPYOp, info, det, a, b)
	if err != nil {
		return nil, err
	}
	// Asynchronous support is optional for custom kernel providers.
	g, _ := dispatch.ResolveVector(e.Dispatcher(), o.AXPYAsyncOp, info, det, a, b)
	return &PreparedAXPY[T]{e: e, y: y, x: x, sync: f, async: g}, nil
}
func (p *PreparedAXPY[T]) Run(ctx context.Context, alpha T) error {
	if p == nil || p.e == nil {
		return compute.ErrInvalidExecution
	}
	if err := validate(ctx, p.e, true, p.y, p.x); err != nil {
		return err
	}
	return p.e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return p.sync(c, k, p.y, p.x, alpha) })
}
func (p *PreparedAXPY[T]) Submit(ctx context.Context, s *compute.Stream, alpha T) error {
	if p == nil || p.e == nil || s.Device() != p.e.Device() {
		return compute.ErrInvalidExecution
	}
	if p.async == nil {
		return dispatch.ErrUnsupportedKernel
	}
	if s.Execution().Options() != p.e.Options() {
		return compute.ErrInvalidExecution
	}
	if err := validate(ctx, p.e, true, p.y, p.x); err != nil {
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
	info, det := e.Device().Info(), e.Options().Deterministic
	a := vectorOperand(x)
	f, err := dispatch.ResolveVector(e.Dispatcher(), o.ScaleOp, info, det, a)
	if err != nil {
		return nil, err
	}
	g, _ := dispatch.ResolveVector(e.Dispatcher(), o.ScaleAsyncOp, info, det, a)
	return &PreparedScale[T]{e: e, x: x, sync: f, async: g}, nil
}
func (p *PreparedScale[T]) Run(ctx context.Context, alpha T) error {
	if p == nil || p.e == nil {
		return compute.ErrInvalidExecution
	}
	if err := validate(ctx, p.e, true, p.x); err != nil {
		return err
	}
	return p.e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return p.sync(c, k, p.x, alpha) })
}
func (p *PreparedScale[T]) Submit(ctx context.Context, s *compute.Stream, alpha T) error {
	if p == nil || p.e == nil || s.Device() != p.e.Device() {
		return compute.ErrInvalidExecution
	}
	if p.async == nil {
		return dispatch.ErrUnsupportedKernel
	}
	if s.Execution().Options() != p.e.Options() {
		return compute.ErrInvalidExecution
	}
	if err := validate(ctx, p.e, true, p.x); err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return p.async(c, k, p.x, alpha) })
}
