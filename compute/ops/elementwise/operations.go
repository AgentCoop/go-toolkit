// Package elementwise defines typed real-valued transforms on strided vectors.
package elementwise

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

type Real interface{ float32 | float64 }
type Kernel[T Real] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], T, T) error
type Operations[T Real] struct {
	BasicOperations[T]
	ExtendedReal[T]
	AbsOp, AbsAsyncOp               dispatch.Operation[Kernel[T]]
	SqrtOp, SqrtAsyncOp             dispatch.Operation[Kernel[T]]
	ExpOp, ExpAsyncOp               dispatch.Operation[Kernel[T]]
	LogOp, LogAsyncOp               dispatch.Operation[Kernel[T]]
	ReciprocalOp, ReciprocalAsyncOp dispatch.Operation[Kernel[T]]
	PowOp, PowAsyncOp               dispatch.Operation[Kernel[T]]
	ClampOp, ClampAsyncOp           dispatch.Operation[Kernel[T]]
}

func define[T Real](suffix string) Operations[T] {
	return Operations[T]{
		BasicOperations: basic[T](suffix), ExtendedReal: extendedReal[T](suffix),
		AbsOp: dispatch.Define[Kernel[T]]("elementwise.abs." + suffix), AbsAsyncOp: dispatch.Define[Kernel[T]]("elementwise.abs.async." + suffix),
		SqrtOp: dispatch.Define[Kernel[T]]("elementwise.sqrt." + suffix), SqrtAsyncOp: dispatch.Define[Kernel[T]]("elementwise.sqrt.async." + suffix),
		ExpOp: dispatch.Define[Kernel[T]]("elementwise.exp." + suffix), ExpAsyncOp: dispatch.Define[Kernel[T]]("elementwise.exp.async." + suffix),
		LogOp: dispatch.Define[Kernel[T]]("elementwise.log." + suffix), LogAsyncOp: dispatch.Define[Kernel[T]]("elementwise.log.async." + suffix),
		ReciprocalOp: dispatch.Define[Kernel[T]]("elementwise.reciprocal." + suffix), ReciprocalAsyncOp: dispatch.Define[Kernel[T]]("elementwise.reciprocal.async." + suffix),
		PowOp: dispatch.Define[Kernel[T]]("elementwise.pow." + suffix), PowAsyncOp: dispatch.Define[Kernel[T]]("elementwise.pow.async." + suffix),
		ClampOp: dispatch.Define[Kernel[T]]("elementwise.clamp." + suffix), ClampAsyncOp: dispatch.Define[Kernel[T]]("elementwise.clamp.async." + suffix),
	}
}

var f32 = define[float32]("f32")
var f64 = define[float64]("f64")

func Float32() Operations[float32] { return f32 }
func Float64() Operations[float64] { return f64 }

var ErrClampBounds = errors.New("compute/ops/elementwise: invalid clamp bounds")

func validate[T Real](ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
	if err := execop.Validate(ctx, e, dst, src); err != nil {
		return err
	}
	if dst.Len() != src.Len() {
		return vector.ErrLengthMismatch
	}
	if dst.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if dst.Alias(src) == view.MayOverlap {
		return vector.ErrAliasing
	}
	return nil
}
func apply[T Real](ctx context.Context, e *compute.Execution, op dispatch.Operation[Kernel[T]], dst, src view.Vector[T], a, b T) error {
	if err := validate(ctx, e, dst, src); err != nil {
		return err
	}
	return execop.Run(ctx, e, op, func(c context.Context, k compute.KernelContext, f Kernel[T]) error { return f(c, k, dst, src, a, b) }, dst, src)
}
func submit[T Real](ctx context.Context, s *compute.Stream, op dispatch.Operation[Kernel[T]], dst, src view.Vector[T], a, b T) error {
	if err := validate(ctx, s.Execution(), dst, src); err != nil {
		return err
	}
	return execop.Submit(ctx, s, op, func(c context.Context, k compute.KernelContext, f Kernel[T]) error { return f(c, k, dst, src, a, b) }, dst, src)
}

// Abs applies abs elementwise; exact in-place aliasing is allowed.
func (o Operations[T]) Abs(ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
	return apply(ctx, e, o.AbsOp, dst, src, 0, 0)
}
func (o Operations[T]) AbsAsync(ctx context.Context, s *compute.Stream, dst, src view.Vector[T]) error {
	return submit(ctx, s, o.AbsAsyncOp, dst, src, 0, 0)
}

// Sqrt applies sqrt elementwise; exact in-place aliasing is allowed.
func (o Operations[T]) Sqrt(ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
	return apply(ctx, e, o.SqrtOp, dst, src, 0, 0)
}
func (o Operations[T]) SqrtAsync(ctx context.Context, s *compute.Stream, dst, src view.Vector[T]) error {
	return submit(ctx, s, o.SqrtAsyncOp, dst, src, 0, 0)
}

// Exp applies exp elementwise; exact in-place aliasing is allowed.
func (o Operations[T]) Exp(ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
	return apply(ctx, e, o.ExpOp, dst, src, 0, 0)
}
func (o Operations[T]) ExpAsync(ctx context.Context, s *compute.Stream, dst, src view.Vector[T]) error {
	return submit(ctx, s, o.ExpAsyncOp, dst, src, 0, 0)
}

// Log applies log elementwise; exact in-place aliasing is allowed.
func (o Operations[T]) Log(ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
	return apply(ctx, e, o.LogOp, dst, src, 0, 0)
}
func (o Operations[T]) LogAsync(ctx context.Context, s *compute.Stream, dst, src view.Vector[T]) error {
	return submit(ctx, s, o.LogAsyncOp, dst, src, 0, 0)
}

// Reciprocal applies reciprocal elementwise; exact in-place aliasing is allowed.
func (o Operations[T]) Reciprocal(ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
	return apply(ctx, e, o.ReciprocalOp, dst, src, 0, 0)
}
func (o Operations[T]) ReciprocalAsync(ctx context.Context, s *compute.Stream, dst, src view.Vector[T]) error {
	return submit(ctx, s, o.ReciprocalAsyncOp, dst, src, 0, 0)
}

// Pow applies pow elementwise; exact in-place aliasing is allowed.
func (o Operations[T]) Pow(ctx context.Context, e *compute.Execution, dst, src view.Vector[T], exponent T) error {
	return apply(ctx, e, o.PowOp, dst, src, exponent, 0)
}
func (o Operations[T]) PowAsync(ctx context.Context, s *compute.Stream, dst, src view.Vector[T], exponent T) error {
	return submit(ctx, s, o.PowAsyncOp, dst, src, exponent, 0)
}

// Clamp applies clamp elementwise; exact in-place aliasing is allowed.
func (o Operations[T]) Clamp(ctx context.Context, e *compute.Execution, dst, src view.Vector[T], lo, hi T) error {
	if math.IsNaN(float64(lo)) || math.IsNaN(float64(hi)) || lo > hi {
		return ErrClampBounds
	}
	return apply(ctx, e, o.ClampOp, dst, src, lo, hi)
}
func (o Operations[T]) ClampAsync(ctx context.Context, s *compute.Stream, dst, src view.Vector[T], lo, hi T) error {
	if math.IsNaN(float64(lo)) || math.IsNaN(float64(hi)) || lo > hi {
		return ErrClampBounds
	}
	return submit(ctx, s, o.ClampAsyncOp, dst, src, lo, hi)
}
