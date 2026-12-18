package vector

import (
	"context"

	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
)

// submit resolves and validates before admission. Only these stream-aware
// vector kernels may be submitted through this path.
func submit[F any, T Number](ctx context.Context, s *compute.Stream, op dispatch.Operation[F],
	invoke func(context.Context, compute.KernelContext, F) error, primary view.Vector[T], other ...view.Vector[T]) error {
	exec := s.Execution()
	if err := validate(ctx, exec, true, primary, other...); err != nil {
		return err
	}
	var inline [2]dispatch.VectorOperand
	operands := inline[:1]
	operands[0] = vectorOperand(primary)
	for _, x := range other {
		operands = append(operands, vectorOperand(x))
	}
	fn, err := dispatch.ResolveVector(exec.Dispatcher(), op, exec.Device().Info(), exec.Options().Deterministic, operands...)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return invoke(c, k, fn) })
}

// AXPYAsync submits y = y + alpha*x to the stream. Operands must not be
// accessed from other streams or the host until properly synchronized.
func (o Operations[T]) AXPYAsync(ctx context.Context, s *compute.Stream, y, x view.Vector[T], alpha T) error {
	return submit(ctx, s, o.AXPYAsyncOp, func(c context.Context, k compute.KernelContext, f AXPYKernel[T]) error { return f(c, k, y, x, alpha) }, y, x)
}

// ScaleAsync submits x = alpha*x to the stream.
func (o Operations[T]) ScaleAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], alpha T) error {
	return submit(ctx, s, o.ScaleAsyncOp, func(c context.Context, k compute.KernelContext, f ScaleKernel[T]) error { return f(c, k, x, alpha) }, x)
}

// CopyAsync submits dst = src to the stream.
func (o Operations[T]) CopyAsync(ctx context.Context, s *compute.Stream, dst, src view.Vector[T]) error {
	return submit(ctx, s, o.CopyAsyncOp, func(c context.Context, k compute.KernelContext, f CopyKernel[T]) error { return f(c, k, dst, src) }, dst, src)
}

// AXPYAsync64 submits the standard float64 AXPY operation.
func AXPYAsync64(ctx context.Context, s *compute.Stream, y, x view.Vector[float64], alpha float64) error {
	return f64.AXPYAsync(ctx, s, y, x, alpha)
}

// ScaleAsync64 submits the standard float64 scaling operation.
func ScaleAsync64(ctx context.Context, s *compute.Stream, x view.Vector[float64], alpha float64) error {
	return f64.ScaleAsync(ctx, s, x, alpha)
}

// CopyAsync64 submits the standard float64 copy operation.
func CopyAsync64(ctx context.Context, s *compute.Stream, dst, src view.Vector[float64]) error {
	return f64.CopyAsync(ctx, s, dst, src)
}
