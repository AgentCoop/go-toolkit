// Package random defines explicit-seed, stateless numerical random fills.
// These generators are for simulations, not cryptographic use.
package random

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type Kernel[T elementwise.Real] func(context.Context, compute.KernelContext, view.Vector[T], uint64) error
type Operations[T elementwise.Real] struct{ UniformOp, UniformAsyncOp, NormalOp, NormalAsyncOp dispatch.Operation[Kernel[T]] }

func define[T elementwise.Real](s string) Operations[T] {
	return Operations[T]{
		dispatch.Define[Kernel[T]]("random.uniform." + s), dispatch.Define[Kernel[T]]("random.uniform.async." + s),
		dispatch.Define[Kernel[T]]("random.normal." + s), dispatch.Define[Kernel[T]]("random.normal.async." + s),
	}
}

var f32 = define[float32]("f32")
var f64 = define[float64]("f64")

func Float32() Operations[float32] { return f32 }
func Float64() Operations[float64] { return f64 }
func validate[T elementwise.Real](ctx context.Context, e *compute.Execution, d view.Vector[T]) error {
	if err := execop.Validate(ctx, e, d); err != nil {
		return err
	}
	if d.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	return nil
}
func (o Operations[T]) run(ctx context.Context, e *compute.Execution, op dispatch.Operation[Kernel[T]], d view.Vector[T], seed uint64) error {
	if err := validate(ctx, e, d); err != nil {
		return err
	}
	return execop.Run(ctx, e, op, func(c context.Context, k compute.KernelContext, f Kernel[T]) error { return f(c, k, d, seed) }, d)
}
func (o Operations[T]) submit(ctx context.Context, s *compute.Stream, op dispatch.Operation[Kernel[T]], d view.Vector[T], seed uint64) error {
	if err := validate(ctx, s.Execution(), d); err != nil {
		return err
	}
	return execop.Submit(ctx, s, op, func(c context.Context, k compute.KernelContext, f Kernel[T]) error { return f(c, k, d, seed) }, d)
}

// Uniform fills d with values in [0,1).
func (o Operations[T]) Uniform(ctx context.Context, e *compute.Execution, d view.Vector[T], seed uint64) error {
	return o.run(ctx, e, o.UniformOp, d, seed)
}
func (o Operations[T]) UniformAsync(ctx context.Context, s *compute.Stream, d view.Vector[T], seed uint64) error {
	return o.submit(ctx, s, o.UniformAsyncOp, d, seed)
}

// Normal fills d with standard normal samples (mean 0, variance 1).
func (o Operations[T]) Normal(ctx context.Context, e *compute.Execution, d view.Vector[T], seed uint64) error {
	return o.run(ctx, e, o.NormalOp, d, seed)
}
func (o Operations[T]) NormalAsync(ctx context.Context, s *compute.Stream, d view.Vector[T], seed uint64) error {
	return o.submit(ctx, s, o.NormalAsyncOp, d, seed)
}
