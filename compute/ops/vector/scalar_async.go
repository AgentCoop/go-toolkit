package vector

import (
	"context"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
)

// A scalar operand is currently represented by a one-element vector view.
// This lets it use exactly the same host/device allocation and view contracts.
func validateScalar[T Number](exec *compute.Execution, v view.Vector[T]) error {
	if err := v.ValidateFor(exec); err != nil {
		return err
	}
	if v.Len() != 1 {
		return fmt.Errorf("%w: scalar view must contain one element", ErrLengthMismatch)
	}
	return nil
}

func submitScalar[F any](ctx context.Context, s *compute.Stream, op dispatch.Operation[F], invoke func(context.Context, compute.KernelContext, F) error, operands ...descriptor.Descriptor) error {
	exec := s.Execution()
	req := dispatch.Request{Device: exec.Device().Info(), Operands: operands}
	key, err := req.Key()
	if err != nil {
		return err
	}
	fn, err := dispatch.Resolve(exec.Dispatcher(), op, key, req)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return invoke(c, k, fn) })
}

// DotAsync writes the unconjugated dot product into a one-element result
// view. The result remains on the stream's device and may alias the input.
func (o Operations[T]) DotAsync(ctx context.Context, s *compute.Stream, x, y, result view.Vector[T]) error {
	return o.dotAsync(ctx, s, o.DotAsyncOp, x, y, result)
}

// DotConjAsync writes the Hermitian inner product into a scalar view.
func (o Operations[T]) DotConjAsync(ctx context.Context, s *compute.Stream, x, y, result view.Vector[T]) error {
	return o.dotAsync(ctx, s, o.DotConjAsyncOp, x, y, result)
}
func (o Operations[T]) dotAsync(ctx context.Context, s *compute.Stream, op dispatch.Operation[DotIntoKernel[T]], x, y, result view.Vector[T]) error {
	exec := s.Execution()
	if err := validate(ctx, exec, false, x, y); err != nil {
		return err
	}
	if err := validateScalar(exec, result); err != nil {
		return err
	}
	return submitScalar(ctx, s, op, func(c context.Context, k compute.KernelContext, f DotIntoKernel[T]) error {
		return f(c, k, x, y, result)
	}, x.Descriptor(), y.Descriptor(), result.Descriptor())
}

// Norm1Async writes the L1 norm into a float64 scalar view.
func (o Operations[T]) Norm1Async(ctx context.Context, s *compute.Stream, x view.Vector[T], result view.Vector[float64]) error {
	return o.normAsync(ctx, s, o.Norm1AsyncOp, x, result)
}

// Norm2Async writes the stable Euclidean norm into a float64 scalar view.
func (o Operations[T]) Norm2Async(ctx context.Context, s *compute.Stream, x view.Vector[T], result view.Vector[float64]) error {
	return o.normAsync(ctx, s, o.Norm2AsyncOp, x, result)
}

// NormInfAsync writes the maximum magnitude into a float64 scalar view.
func (o Operations[T]) NormInfAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], result view.Vector[float64]) error {
	return o.normAsync(ctx, s, o.NormInfAsyncOp, x, result)
}
func (o Operations[T]) normAsync(ctx context.Context, s *compute.Stream, op dispatch.Operation[NormIntoKernel[T]], x view.Vector[T], result view.Vector[float64]) error {
	exec := s.Execution()
	if err := validate(ctx, exec, false, x); err != nil {
		return err
	}
	if err := validateScalar(exec, result); err != nil {
		return err
	}
	return submitScalar(ctx, s, op, func(c context.Context, k compute.KernelContext, f NormIntoKernel[T]) error { return f(c, k, x, result) }, x.Descriptor(), result.Descriptor())
}

// ScaleByScalarAsync multiplies x by a one-element device-resident scalar.
// The scalar must not overlap x since native threads read it independently.
func (o Operations[T]) ScaleByScalarAsync(ctx context.Context, s *compute.Stream, x, alpha view.Vector[T]) error {
	exec := s.Execution()
	if err := validate(ctx, exec, true, x); err != nil {
		return err
	}
	if err := validateScalar(exec, alpha); err != nil {
		return err
	}
	if x.Alias(alpha) != view.Disjoint {
		return ErrAliasing
	}
	return submitScalar(ctx, s, o.ScaleByScalarAsyncOp, func(c context.Context, k compute.KernelContext, f ScaleByScalarKernel[T]) error {
		return f(c, k, x, alpha)
	}, x.Descriptor(), alpha.Descriptor())
}
