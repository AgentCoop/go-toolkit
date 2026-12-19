// Package convert provides explicit mixed-precision conversion. No data
// is transferred to a different device and overlapping storage is rejected.
package convert

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type Kernel[D, S vector.Number] func(context.Context, compute.KernelContext, view.Vector[D], view.Vector[S]) error
type Operations[D, S vector.Number] struct {
	Op, AsyncOp dispatch.Operation[Kernel[D, S]]
}

func define[D, S vector.Number](name string) Operations[D, S] {
	return Operations[D, S]{dispatch.Define[Kernel[D, S]]("convert." + name), dispatch.Define[Kernel[D, S]]("convert." + name + ".async")}
}

var f32f64 = define[float64, float32]("f32.f64")
var f64f32 = define[float32, float64]("f64.f32")
var c64c128 = define[complex128, complex64]("c64.c128")
var c128c64 = define[complex64, complex128]("c128.c64")

func Float32ToFloat64() Operations[float64, float32]           { return f32f64 }
func Float64ToFloat32() Operations[float32, float64]           { return f64f32 }
func Complex64ToComplex128() Operations[complex128, complex64] { return c64c128 }
func Complex128ToComplex64() Operations[complex64, complex128] { return c128c64 }
func validate[D, S vector.Number](ctx context.Context, e *compute.Execution, d view.Vector[D], s view.Vector[S]) error {
	if err := execop.Validate(ctx, e, d, s); err != nil {
		return err
	}
	if d.Len() != s.Len() {
		return vector.ErrLengthMismatch
	}
	if d.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if view.Overlaps(d.Dense(), s.Dense()) {
		return vector.ErrAliasing
	}
	return nil
}
func (o Operations[D, S]) Convert(ctx context.Context, e *compute.Execution, d view.Vector[D], s view.Vector[S]) error {
	if err := validate(ctx, e, d, s); err != nil {
		return err
	}
	return execop.Run(ctx, e, o.Op, func(c context.Context, k compute.KernelContext, f Kernel[D, S]) error { return f(c, k, d, s) }, d, s)
}
func (o Operations[D, S]) ConvertAsync(ctx context.Context, s *compute.Stream, d view.Vector[D], x view.Vector[S]) error {
	if err := validate(ctx, s.Execution(), d, x); err != nil {
		return err
	}
	return execop.Submit(ctx, s, o.AsyncOp, func(c context.Context, k compute.KernelContext, f Kernel[D, S]) error { return f(c, k, d, x) }, d, x)
}
