// Package vector defines typed numerical vector operations independently of
// the kernel implementations. All operands borrow an opened compute device;
// operations validate semantics, resolve a registered kernel and run it
// synchronously under an execution lease or asynchronously in a stream.
package vector

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
)

// Number is the set of built-in floating-point scalar types supported by the
// standard operation sets. Named scalar types need distinct typed operators.
type Number interface {
	float32 | float64 | complex64 | complex128
}

// Kernel signatures are shared by all compatible backend implementations.
// Asynchronous operation tokens require kernels that honor KernelContext.NativeStream.
type (
	AXPYKernel[T Number]          func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], T) error
	ScaleKernel[T Number]         func(context.Context, compute.KernelContext, view.Vector[T], T) error
	CopyKernel[T Number]          func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T]) error
	DotKernel[T Number]           func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T]) (T, error)
	NormKernel[T Number]          func(context.Context, compute.KernelContext, view.Vector[T]) (float64, error)
	DotIntoKernel[T Number]       func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[T]) error
	NormIntoKernel[T Number]      func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[float64]) error
	AXPBYKernel[T Number]         func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], T, T) error
	BinaryKernel[T Number]        func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T]) error
	AXPYByScalarKernel[T Number]  func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[T]) error
	SumKernel[T Number]           func(context.Context, compute.KernelContext, view.Vector[T]) (T, error)
	SumIntoKernel[T Number]       func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T]) error
	ScaleByScalarKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T]) error
)

// Operations contains a scalar type's stable, typed operation tokens. Copies
// preserve token identity. Kernel providers obtain tokens from Float32,
// Float64, Complex64 or Complex128 rather than defining them again.
type Operations[T Number] struct {
	BLASOperations[T]
	LinearCombinationCheckedAsyncOp                                                                 dispatch.Operation[CheckedCombinationKernel[T]]
	LinearCombinationOp, LinearCombinationAsyncOp                                                   dispatch.Operation[CombinationKernel[T]]
	GatherOp, ScatterOp                                                                             dispatch.Operation[IndexedKernel[T]]
	NormalizeOp, NormalizeAsyncOp                                                                   dispatch.Operation[NormalizeKernel[T]]
	MinOp, MaxOp                                                                                    dispatch.Operation[ExtremaKernel[T]]
	FillOp, FillAsyncOp                                                                             dispatch.Operation[ScaleKernel[T]]
	AXPBYOp, AXPBYAsyncOp                                                                           dispatch.Operation[AXPBYKernel[T]]
	AddOp, AddAsyncOp, SubOp, SubAsyncOp, MulOp, MulAsyncOp, DivOp, DivAsyncOp, SwapOp, SwapAsyncOp dispatch.Operation[BinaryKernel[T]]
	AXPYByScalarAsyncOp                                                                             dispatch.Operation[AXPYByScalarKernel[T]]
	SumOp                                                                                           dispatch.Operation[SumKernel[T]]
	SumAsyncOp                                                                                      dispatch.Operation[SumIntoKernel[T]]
	AXPYOp                                                                                          dispatch.Operation[AXPYKernel[T]]
	AXPYAsyncOp                                                                                     dispatch.Operation[AXPYKernel[T]]
	ScaleOp                                                                                         dispatch.Operation[ScaleKernel[T]]
	ScaleAsyncOp                                                                                    dispatch.Operation[ScaleKernel[T]]
	CopyOp                                                                                          dispatch.Operation[CopyKernel[T]]
	CopyAsyncOp                                                                                     dispatch.Operation[CopyKernel[T]]
	DotOp                                                                                           dispatch.Operation[DotKernel[T]]
	DotConjOp                                                                                       dispatch.Operation[DotKernel[T]]
	Norm1Op                                                                                         dispatch.Operation[NormKernel[T]]
	Norm2Op                                                                                         dispatch.Operation[NormKernel[T]]
	NormInfOp                                                                                       dispatch.Operation[NormKernel[T]]
	DotAsyncOp                                                                                      dispatch.Operation[DotIntoKernel[T]]
	DotConjAsyncOp                                                                                  dispatch.Operation[DotIntoKernel[T]]
	Norm1AsyncOp                                                                                    dispatch.Operation[NormIntoKernel[T]]
	Norm2AsyncOp                                                                                    dispatch.Operation[NormIntoKernel[T]]
	NormInfAsyncOp                                                                                  dispatch.Operation[NormIntoKernel[T]]
	ScaleByScalarAsyncOp                                                                            dispatch.Operation[ScaleByScalarKernel[T]]
}

func newOperations[T Number](suffix string) Operations[T] {
	return Operations[T]{
		BLASOperations:                  defineBLAS[T](suffix),
		LinearCombinationCheckedAsyncOp: dispatch.Define[CheckedCombinationKernel[T]]("vector.linear_combination.checked.async." + suffix),
		LinearCombinationOp:             dispatch.Define[CombinationKernel[T]]("vector.linear_combination." + suffix),
		LinearCombinationAsyncOp:        dispatch.Define[CombinationKernel[T]]("vector.linear_combination.async." + suffix),
		GatherOp:                        dispatch.Define[IndexedKernel[T]]("vector.gather." + suffix), ScatterOp: dispatch.Define[IndexedKernel[T]]("vector.scatter." + suffix),
		NormalizeOp: dispatch.Define[NormalizeKernel[T]]("vector.normalize." + suffix), NormalizeAsyncOp: dispatch.Define[NormalizeKernel[T]]("vector.normalize.async." + suffix),
		MinOp: dispatch.Define[ExtremaKernel[T]]("vector.min." + suffix), MaxOp: dispatch.Define[ExtremaKernel[T]]("vector.max." + suffix),
		FillOp:               dispatch.Define[ScaleKernel[T]]("vector.fill." + suffix),
		FillAsyncOp:          dispatch.Define[ScaleKernel[T]]("vector.fill.async." + suffix),
		AXPBYOp:              dispatch.Define[AXPBYKernel[T]]("vector.axpby." + suffix),
		AXPBYAsyncOp:         dispatch.Define[AXPBYKernel[T]]("vector.axpby.async." + suffix),
		AddOp:                dispatch.Define[BinaryKernel[T]]("vector.add." + suffix),
		AddAsyncOp:           dispatch.Define[BinaryKernel[T]]("vector.add.async." + suffix),
		SubOp:                dispatch.Define[BinaryKernel[T]]("vector.sub." + suffix),
		SubAsyncOp:           dispatch.Define[BinaryKernel[T]]("vector.sub.async." + suffix),
		MulOp:                dispatch.Define[BinaryKernel[T]]("vector.mul." + suffix),
		MulAsyncOp:           dispatch.Define[BinaryKernel[T]]("vector.mul.async." + suffix),
		DivOp:                dispatch.Define[BinaryKernel[T]]("vector.div." + suffix),
		DivAsyncOp:           dispatch.Define[BinaryKernel[T]]("vector.div.async." + suffix),
		SwapOp:               dispatch.Define[BinaryKernel[T]]("vector.swap." + suffix),
		SwapAsyncOp:          dispatch.Define[BinaryKernel[T]]("vector.swap.async." + suffix),
		AXPYByScalarAsyncOp:  dispatch.Define[AXPYByScalarKernel[T]]("vector.axpy.scalar.async." + suffix),
		SumOp:                dispatch.Define[SumKernel[T]]("vector.sum." + suffix),
		SumAsyncOp:           dispatch.Define[SumIntoKernel[T]]("vector.sum.async." + suffix),
		AXPYOp:               dispatch.Define[AXPYKernel[T]]("vector.axpy." + suffix),
		AXPYAsyncOp:          dispatch.Define[AXPYKernel[T]]("vector.axpy.async." + suffix),
		ScaleOp:              dispatch.Define[ScaleKernel[T]]("vector.scale." + suffix),
		ScaleAsyncOp:         dispatch.Define[ScaleKernel[T]]("vector.scale.async." + suffix),
		CopyOp:               dispatch.Define[CopyKernel[T]]("vector.copy." + suffix),
		CopyAsyncOp:          dispatch.Define[CopyKernel[T]]("vector.copy.async." + suffix),
		DotOp:                dispatch.Define[DotKernel[T]]("vector.dot." + suffix),
		DotConjOp:            dispatch.Define[DotKernel[T]]("vector.dotconj." + suffix),
		Norm1Op:              dispatch.Define[NormKernel[T]]("vector.norm1." + suffix),
		Norm2Op:              dispatch.Define[NormKernel[T]]("vector.norm2." + suffix),
		NormInfOp:            dispatch.Define[NormKernel[T]]("vector.norminf." + suffix),
		DotAsyncOp:           dispatch.Define[DotIntoKernel[T]]("vector.dot.async." + suffix),
		DotConjAsyncOp:       dispatch.Define[DotIntoKernel[T]]("vector.dotconj.async." + suffix),
		Norm1AsyncOp:         dispatch.Define[NormIntoKernel[T]]("vector.norm1.async." + suffix),
		Norm2AsyncOp:         dispatch.Define[NormIntoKernel[T]]("vector.norm2.async." + suffix),
		NormInfAsyncOp:       dispatch.Define[NormIntoKernel[T]]("vector.norminf.async." + suffix),
		ScaleByScalarAsyncOp: dispatch.Define[ScaleByScalarKernel[T]]("vector.scale.scalar.async." + suffix),
	}
}

var (
	f32  = newOperations[float32]("f32")
	f64  = newOperations[float64]("f64")
	c64  = newOperations[complex64]("c64")
	c128 = newOperations[complex128]("c128")
)

// Float32 returns the standard float32 operation set.
func Float32() Operations[float32] { return f32 }

// Float64 returns the standard float64 operation set.
func Float64() Operations[float64] { return f64 }

// Complex64 returns the standard complex64 operation set.
func Complex64() Operations[complex64] { return c64 }

// Complex128 returns the standard complex128 operation set.
func Complex128() Operations[complex128] { return c128 }

// For returns the existing operation set for a built-in number type.
func For[T Number]() Operations[T] {
	var z T
	switch any(z).(type) {
	case float32:
		return any(f32).(Operations[T])
	case float64:
		return any(f64).(Operations[T])
	case complex64:
		return any(c64).(Operations[T])
	default:
		return any(c128).(Operations[T])
	}
}
