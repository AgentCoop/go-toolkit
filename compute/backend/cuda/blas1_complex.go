package cuda

import (
	"context"
	"encoding/binary"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

func decodeComplexBLAS[T vector.Number](b []byte) T {
	if len(b) == 8 {
		return any(complex(math.Float32frombits(binary.LittleEndian.Uint32(b)), math.Float32frombits(binary.LittleEndian.Uint32(b[4:])))).(T)
	}
	return any(complex(blasResultFloat(b), blasResultFloat(b[8:]))).(T)
}

// Register the legacy vector tokens as well as the newer out-of-place
// elementwise and reduction APIs. Matrix/scalar wrappers reuse these tokens.
func registerComplexBLASExtensions[T vector.Number](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, suffix string) error {
	fill := vector.ScaleKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[T], a T) error {
		ar, ai := blasCoefficient(a)
		return runNumerical(c, k, "l1_fill_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), alpha: ar, offsets: math.Float64bits(ai)}, nil, bindNumeric(d, outSlot))
	})
	if err := numericPair(r, key, o.FillOp, o.FillAsyncOp, fill); err != nil {
		return err
	}
	axpby := vector.AXPBYKernel[T](func(c context.Context, k compute.KernelContext, d, x view.Vector[T], a, b T) error {
		ar, ai := blasCoefficient(a)
		br, bi := blasCoefficient(b)
		return runNumerical(c, k, "l1_axpby_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), alpha: ar, beta: br, offsets: math.Float64bits(ai), indices: math.Float64bits(bi)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
	})
	if err := numericPair(r, key, o.AXPBYOp, o.AXPBYAsyncOp, axpby); err != nil {
		return err
	}
	for _, p := range []struct {
		op, async dispatch.Operation[vector.BinaryKernel[T]]
		kind      int
	}{{o.AddOp, o.AddAsyncOp, 0}, {o.SubOp, o.SubAsyncOp, 1}, {o.MulOp, o.MulAsyncOp, 2}, {o.DivOp, o.DivAsyncOp, 3}} {
		f := vector.BinaryKernel[T](func(c context.Context, k compute.KernelContext, y, x view.Vector[T]) error {
			return runNumerical(c, k, "ew_arith_"+suffix, launchArgs{n: y.Len(), ys: y.Stride(), xs: y.Stride(), rs: x.Stride(), inner: p.kind}, nil, bindNumeric(y, outSlot), bindNumeric(y, inputSlot), bindNumeric(x, auxSlot))
		})
		if err := numericPair(r, key, p.op, p.async, f); err != nil {
			return err
		}
	}
	sc := vector.ScaleByScalarKernel[T](func(c context.Context, k compute.KernelContext, x, a view.Vector[T]) error {
		return runNumerical(c, k, "l1_scale_scalar_"+suffix, launchArgs{n: x.Len(), ys: x.Stride()}, nil, bindNumeric(x, outSlot), bindNumeric(a, auxSlot))
	})
	if err := numericRegister(r, key, o.ScaleByScalarAsyncOp, sc); err != nil {
		return err
	}
	ax := vector.AXPYByScalarKernel[T](func(c context.Context, k compute.KernelContext, y, x, a view.Vector[T]) error {
		return runNumerical(c, k, "l1_axpy_scalar_"+suffix, launchArgs{n: y.Len(), ys: y.Stride(), xs: x.Stride()}, nil, bindNumeric(y, outSlot), bindNumeric(x, inputSlot), bindNumeric(a, auxSlot))
	})
	if err := numericRegister(r, key, o.AXPYByScalarAsyncOp, ax); err != nil {
		return err
	}
	sum := vector.SumKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T]) (T, error) {
		b, err := runBLASResult(c, k, "red_sum_"+suffix, x, x, 0, view.DTypeOf[T]().Size())
		if err != nil {
			var z T
			return z, err
		}
		return decodeComplexBLAS[T](b), nil
	})
	if err := numericRegister(r, key, o.SumOp, sum); err != nil {
		return err
	}
	into := vector.SumIntoKernel[T](func(c context.Context, k compute.KernelContext, x, d view.Vector[T]) error {
		return runNumerical(c, k, "red_sum_"+suffix, launchArgs{n: 1, inner: x.Len(), xs: x.Stride()}, nil, bindNumeric(x, inputSlot), bindNumeric(d, outSlot))
	})
	return numericRegister(r, key, o.SumAsyncOp, into)
}
