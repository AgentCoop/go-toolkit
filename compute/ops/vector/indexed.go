package vector

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/view"
)

var ErrIndex = errors.New("compute/ops/vector: index out of bounds")

type IndexedKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[int32]) error
type NormalizeKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T]) error

func indexedValidate[T Number](ctx context.Context, e *compute.Execution, dst, src view.Vector[T], indices view.Vector[int32], scatter bool) error {
	if err := execop.Validate(ctx, e, dst, src, indices); err != nil {
		return err
	}
	if (scatter && src.Len() != indices.Len()) || (!scatter && dst.Len() != indices.Len()) {
		return ErrLengthMismatch
	}
	if dst.MaySelfOverlap() {
		return ErrOverlappingOutput
	}
	if dst.Alias(src) != view.Disjoint || view.Overlaps(dst.Dense(), indices.Dense()) {
		return ErrAliasing
	}
	return nil
}

// Gather computes dst[i]=src[indices[i]]. All indices are checked before
// any output is modified. It is intentionally synchronous.
func (o Operations[T]) Gather(ctx context.Context, e *compute.Execution, dst, src view.Vector[T], indices view.Vector[int32]) error {
	if err := indexedValidate(ctx, e, dst, src, indices, false); err != nil {
		return err
	}
	return execop.Run(ctx, e, o.GatherOp, func(c context.Context, k compute.KernelContext, f IndexedKernel[T]) error {
		return f(c, k, dst, src, indices)
	}, dst, src, indices)
}

// Scatter computes dst[indices[i]]=src[i]. Duplicate indices use the last
// logical input. Invalid indices leave the entire destination unchanged.
func (o Operations[T]) Scatter(ctx context.Context, e *compute.Execution, dst, src view.Vector[T], indices view.Vector[int32]) error {
	if err := indexedValidate(ctx, e, dst, src, indices, true); err != nil {
		return err
	}
	return execop.Run(ctx, e, o.ScatterOp, func(c context.Context, k compute.KernelContext, f IndexedKernel[T]) error {
		return f(c, k, dst, src, indices)
	}, dst, src, indices)
}

// Normalize divides x by its Euclidean norm in place using scaled
// accumulation; a zero vector remains unchanged.
func (o Operations[T]) Normalize(ctx context.Context, e *compute.Execution, x view.Vector[T]) error {
	if err := validate(ctx, e, true, x); err != nil {
		return err
	}
	return execop.Run(ctx, e, o.NormalizeOp, func(c context.Context, k compute.KernelContext, f NormalizeKernel[T]) error { return f(c, k, x) }, x)
}
func (o Operations[T]) NormalizeAsync(ctx context.Context, s *compute.Stream, x view.Vector[T]) error {
	return submit(ctx, s, o.NormalizeAsyncOp, func(c context.Context, k compute.KernelContext, f NormalizeKernel[T]) error { return f(c, k, x) }, x)
}
