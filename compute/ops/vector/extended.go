package vector

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
)

// Fill assigns the same scalar to every output element.
func (o Operations[T]) Fill(ctx context.Context, e *compute.Execution, x view.Vector[T], value T) error {
	if err := validate(ctx, e, true, x); err != nil {
		return err
	}
	_, err := execute(ctx, e, o.FillOp, func(c context.Context, k compute.KernelContext, f ScaleKernel[T]) (struct{}, error) {
		return struct{}{}, f(c, k, x, value)
	}, x)
	return err
}
func (o Operations[T]) FillAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], value T) error {
	return submit(ctx, s, o.FillAsyncOp, func(c context.Context, k compute.KernelContext, f ScaleKernel[T]) error { return f(c, k, x, value) }, x)
}

// AXPBY computes y = alpha*x + beta*y with no intermediate temporary.
func (o Operations[T]) AXPBY(ctx context.Context, e *compute.Execution, y, x view.Vector[T], alpha, beta T) error {
	if err := validate(ctx, e, true, y, x); err != nil {
		return err
	}
	_, err := execute(ctx, e, o.AXPBYOp, func(c context.Context, k compute.KernelContext, f AXPBYKernel[T]) (struct{}, error) {
		return struct{}{}, f(c, k, y, x, alpha, beta)
	}, y, x)
	return err
}
func (o Operations[T]) AXPBYAsync(ctx context.Context, s *compute.Stream, y, x view.Vector[T], alpha, beta T) error {
	return submit(ctx, s, o.AXPBYAsyncOp, func(c context.Context, k compute.KernelContext, f AXPBYKernel[T]) error {
		return f(c, k, y, x, alpha, beta)
	}, y, x)
}
func (o Operations[T]) binary(ctx context.Context, e *compute.Execution, op dispatch.Operation[BinaryKernel[T]], y, x view.Vector[T], swap bool) error {
	if err := validate(ctx, e, true, y, x); err != nil {
		return err
	}
	if swap && x.MaySelfOverlap() {
		return ErrOverlappingOutput
	}
	_, err := execute(ctx, e, op, func(c context.Context, k compute.KernelContext, f BinaryKernel[T]) (struct{}, error) {
		return struct{}{}, f(c, k, y, x)
	}, y, x)
	return err
}
func (o Operations[T]) binaryAsync(ctx context.Context, s *compute.Stream, op dispatch.Operation[BinaryKernel[T]], y, x view.Vector[T], swap bool) error {
	if swap && x.MaySelfOverlap() {
		return ErrOverlappingOutput
	}
	return submit(ctx, s, op, func(c context.Context, k compute.KernelContext, f BinaryKernel[T]) error { return f(c, k, y, x) }, y, x)
}

// Add adds x to y.
func (o Operations[T]) Add(ctx context.Context, e *compute.Execution, y, x view.Vector[T]) error {
	return o.binary(ctx, e, o.AddOp, y, x, false)
}
func (o Operations[T]) AddAsync(ctx context.Context, s *compute.Stream, y, x view.Vector[T]) error {
	return o.binaryAsync(ctx, s, o.AddAsyncOp, y, x, false)
}

// Sub subtracts x from y.
func (o Operations[T]) Sub(ctx context.Context, e *compute.Execution, y, x view.Vector[T]) error {
	return o.binary(ctx, e, o.SubOp, y, x, false)
}
func (o Operations[T]) SubAsync(ctx context.Context, s *compute.Stream, y, x view.Vector[T]) error {
	return o.binaryAsync(ctx, s, o.SubAsyncOp, y, x, false)
}

// Mul multiplies y elementwise by x.
func (o Operations[T]) Mul(ctx context.Context, e *compute.Execution, y, x view.Vector[T]) error {
	return o.binary(ctx, e, o.MulOp, y, x, false)
}
func (o Operations[T]) MulAsync(ctx context.Context, s *compute.Stream, y, x view.Vector[T]) error {
	return o.binaryAsync(ctx, s, o.MulAsyncOp, y, x, false)
}

// Div divides y elementwise by x.
func (o Operations[T]) Div(ctx context.Context, e *compute.Execution, y, x view.Vector[T]) error {
	return o.binary(ctx, e, o.DivOp, y, x, false)
}
func (o Operations[T]) DivAsync(ctx context.Context, s *compute.Stream, y, x view.Vector[T]) error {
	return o.binaryAsync(ctx, s, o.DivAsyncOp, y, x, false)
}

// Swap exchanges x and y.
func (o Operations[T]) Swap(ctx context.Context, e *compute.Execution, y, x view.Vector[T]) error {
	return o.binary(ctx, e, o.SwapOp, y, x, true)
}
func (o Operations[T]) SwapAsync(ctx context.Context, s *compute.Stream, y, x view.Vector[T]) error {
	return o.binaryAsync(ctx, s, o.SwapAsyncOp, y, x, true)
}

// AXPYByScalarAsync consumes a resident one-element coefficient. It must
// be disjoint from the updated vector.
func (o Operations[T]) AXPYByScalarAsync(ctx context.Context, s *compute.Stream, y, x, alpha view.Vector[T]) error {
	e := s.Execution()
	if err := validate(ctx, e, true, y, x); err != nil {
		return err
	}
	if err := validateScalar(e, alpha); err != nil {
		return err
	}
	if y.Alias(alpha) != view.Disjoint {
		return ErrAliasing
	}
	return submitScalar(ctx, s, o.AXPYByScalarAsyncOp, func(c context.Context, k compute.KernelContext, f AXPYByScalarKernel[T]) error {
		return f(c, k, y, x, alpha)
	}, vectorOperand(y), vectorOperand(x), vectorOperand(alpha))
}

// Sum returns the sum in the input precision.
func (o Operations[T]) Sum(ctx context.Context, e *compute.Execution, x view.Vector[T]) (T, error) {
	if err := validate(ctx, e, false, x); err != nil {
		var z T
		return z, err
	}
	return execute(ctx, e, o.SumOp, func(c context.Context, k compute.KernelContext, f SumKernel[T]) (T, error) { return f(c, k, x) }, x)
}

// SumAsync writes a resident sum into a one-element result.
func (o Operations[T]) SumAsync(ctx context.Context, s *compute.Stream, x, result view.Vector[T]) error {
	e := s.Execution()
	if err := validate(ctx, e, false, x); err != nil {
		return err
	}
	if err := validateScalar(e, result); err != nil {
		return err
	}
	return submitScalar(ctx, s, o.SumAsyncOp, func(c context.Context, k compute.KernelContext, f SumIntoKernel[T]) error { return f(c, k, x, result) }, vectorOperand(x), vectorOperand(result))
}
