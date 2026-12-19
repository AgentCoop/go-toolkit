// Package reduction provides reusable multi-result reductions.
package reduction

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type DotPairKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[T], view.Vector[T]) error
type Operations[T vector.Number] struct {
	Core[T]
	DotPairOp, DotPairAsyncOp dispatch.Operation[DotPairKernel[T]]
	v                         vector.Operations[T]
}

func define[T vector.Number](s string, v vector.Operations[T]) Operations[T] {
	return Operations[T]{
		core[T](s),
		dispatch.Define[DotPairKernel[T]]("reduction.dotpair." + s), dispatch.Define[DotPairKernel[T]]("reduction.dotpair.async." + s), v,
	}
}

var f32 = define("f32", vector.Float32())
var f64 = define("f64", vector.Float64())
var c64 = define("c64", vector.Complex64())
var c128 = define("c128", vector.Complex128())

func Float32() Operations[float32]       { return f32 }
func Float64() Operations[float64]       { return f64 }
func Complex64() Operations[complex64]   { return c64 }
func Complex128() Operations[complex128] { return c128 }
func pairValidate[T vector.Number](ctx context.Context, e *compute.Execution, out, x, y, z view.Vector[T]) error {
	if err := execop.Validate(ctx, e, out, x, y, z); err != nil {
		return err
	}
	if out.Len() != 2 || x.Len() != y.Len() || x.Len() != z.Len() {
		return vector.ErrLengthMismatch
	}
	if out.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if out.Alias(x) != view.Disjoint || out.Alias(y) != view.Disjoint || out.Alias(z) != view.Disjoint {
		return vector.ErrAliasing
	}
	return nil
}

// DotPair computes [dot(x,y),dot(x,z)] in one traversal. Output is resident.
func (o Operations[T]) DotPair(ctx context.Context, e *compute.Execution, out, x, y, z view.Vector[T]) error {
	if err := pairValidate(ctx, e, out, x, y, z); err != nil {
		return err
	}
	return execop.Run(ctx, e, o.DotPairOp, func(c context.Context, k compute.KernelContext, f DotPairKernel[T]) error {
		return f(c, k, out, x, y, z)
	}, out, x, y, z)
}
func (o Operations[T]) DotPairAsync(ctx context.Context, s *compute.Stream, out, x, y, z view.Vector[T]) error {
	if err := pairValidate(ctx, s.Execution(), out, x, y, z); err != nil {
		return err
	}
	return execop.Submit(ctx, s, o.DotPairAsyncOp, func(c context.Context, k compute.KernelContext, f DotPairKernel[T]) error {
		return f(c, k, out, x, y, z)
	}, out, x, y, z)
}

// DotBatch and Norm2Batch write one result per input pair/vector, ordered
// in the caller's batch. Each item uses the registered vector reduction.
type DotItem[T vector.Number] struct {
	X, Y   view.Vector[T]
	Result view.ScalarView[T]
}
type NormItem[T vector.Number] struct {
	X      view.Vector[T]
	Result view.ScalarView[float64]
}

func (o Operations[T]) DotBatchAsync(ctx context.Context, s *compute.Stream, batch []DotItem[T]) error {
	e := s.Execution()
	if err := execop.Validate(ctx, e); err != nil {
		return err
	}
	for _, b := range batch {
		if err := execop.Validate(ctx, e, b.X, b.Y, b.Result.Vector()); err != nil {
			return err
		}
		if b.X.Len() != b.Y.Len() || b.Result.Vector().Len() != 1 {
			return vector.ErrLengthMismatch
		}
	}
	for _, b := range batch {
		if err := o.v.DotAsync(ctx, s, b.X, b.Y, b.Result.Vector()); err != nil {
			return err
		}
	}
	return nil
}
func (o Operations[T]) Norm2BatchAsync(ctx context.Context, s *compute.Stream, batch []NormItem[T]) error {
	e := s.Execution()
	if err := execop.Validate(ctx, e); err != nil {
		return err
	}
	for _, b := range batch {
		if err := execop.Validate(ctx, e, b.X, b.Result.Vector()); err != nil {
			return err
		}
		if b.Result.Vector().Len() != 1 {
			return vector.ErrLengthMismatch
		}
	}
	for _, b := range batch {
		if err := o.v.Norm2Async(ctx, s, b.X, b.Result.Vector()); err != nil {
			return err
		}
	}
	return nil
}

// DotBatch runs a resident batch through an explicitly created, drained
// stream. It requires stream support and does not read host scalars.
func (o Operations[T]) DotBatch(ctx context.Context, e *compute.Execution, batch []DotItem[T]) error {
	if err := execop.Validate(ctx, e); err != nil {
		return err
	}
	s, err := e.NewStream(ctx)
	if err != nil {
		return err
	}
	if err = o.DotBatchAsync(ctx, s, batch); err != nil {
		return errors.Join(err, s.Close())
	}
	return errors.Join(s.Synchronize(ctx), s.Close())
}
func (o Operations[T]) Norm2Batch(ctx context.Context, e *compute.Execution, batch []NormItem[T]) error {
	if err := execop.Validate(ctx, e); err != nil {
		return err
	}
	s, err := e.NewStream(ctx)
	if err != nil {
		return err
	}
	if err = o.Norm2BatchAsync(ctx, s, batch); err != nil {
		return errors.Join(err, s.Close())
	}
	return errors.Join(s.Synchronize(ctx), s.Close())
}
