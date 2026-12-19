package cuda

import (
	"context"
	"encoding/binary"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

// runBLASResult uses the context-owned synchronous scratch allocation.
// Only the result scalar is read back, never the numerical operands.
func runBLASResult[T vector.Number](ctx context.Context, k compute.KernelContext, name string, x, y view.Vector[T], flags uint64, size int) ([]byte, error) {
	d, ok := k.Device().(*Device)
	if !ok {
		return nil, backend.ErrUnsupportedCapability
	}
	rx, err := k.Buffer(x.Buffer())
	if err != nil {
		return nil, err
	}
	ry, err := k.Buffer(y.Buffer())
	if err != nil {
		return nil, err
	}
	xb, xok := rx.(*buffer)
	yb, yok := ry.(*buffer)
	if !xok || !yok || xb.dev != d || yb.dev != d {
		return nil, memory.ErrInvalidBuffer
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || xb.closed || yb.closed {
		return nil, memory.ErrClosed
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	result := make([]byte, size)
	if x.Len() == 0 {
		return result, nil
	}
	if err = d.loadModuleLocked(&d.numericalModule, numericalModule); err != nil {
		return nil, err
	}
	if d.reductionWorkspace == 0 {
		d.reductionWorkspace, err = d.api.alloc(d.handle, reductionWorkspaceBytes)
		if err != nil {
			return nil, err
		}
	}
	q, err := d.synchronousQueueLocked()
	if err != nil {
		return nil, err
	}
	width := view.DTypeOf[T]().Size()
	args := launchArgs{n: 1, inner: x.Len(), x: xb.ptr + uint64(x.Offset()*width), aux: yb.ptr + uint64(y.Offset()*width), y: d.reductionWorkspace, xs: x.Stride(), cs: y.Stride(), flags: flags, stream: q}
	err = d.launchLocked(&d.numericalModule, name, args)
	err = errors.Join(err, d.waitQueueLocked(q))
	if err != nil {
		return nil, err
	}
	if err = d.api.read(d.handle, args.y, result); err != nil {
		return nil, err
	}
	return result, nil
}
func blasResultFloat(b []byte) float64 { return math.Float64frombits(binary.LittleEndian.Uint64(b)) }
func registerBLAS1[T vector.Number](r *dispatch.Registry, o vector.Operations[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	if err := registerResidentRotations(r, o, key, suffix); err != nil {
		return err
	}
	rotate := vector.RotationKernel[T](func(ctx context.Context, k compute.KernelContext, x, y view.Vector[T], a, b, c, d T) error {
		ar, _ := blasCoefficient(a)
		br, bi := blasCoefficient(b)
		cr, _ := blasCoefficient(c)
		dr, _ := blasCoefficient(d)
		args := launchArgs{n: x.Len(), xs: x.Stride(), ys: y.Stride(), alpha: ar, beta: br, aux: math.Float64bits(bi), offsets: math.Float64bits(cr), indices: math.Float64bits(dr)}
		return runNumerical(ctx, k, "l1_rotate_"+suffix, args, nil, bindNumeric(x, inputSlot), bindNumeric(y, outSlot))
	})
	if err := numericPair(r, key, o.RotateOp, o.RotateAsyncOp, rotate); err != nil {
		return err
	}
	registerNorm := func(name string, op dispatch.Operation[vector.NormKernel[T]], async dispatch.Operation[vector.NormIntoKernel[T]]) error {
		entry := "l1_" + name + "_" + suffix
		norm := vector.NormKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T]) (float64, error) {
			b, err := runBLASResult(c, k, entry, x, x, 0, 8)
			if err != nil {
				return 0, err
			}
			return blasResultFloat(b), nil
		})
		if err := numericRegister(r, key, op, norm); err != nil {
			return err
		}
		return numericRegister(r, key, async, vector.NormIntoKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T], out view.Vector[float64]) error {
			return runNumerical(c, k, entry, launchArgs{n: 1, inner: x.Len(), xs: x.Stride()}, nil, bindNumeric(x, inputSlot), bindNumeric(out, outSlot))
		}))
	}
	if err := registerNorm("asum", o.ASUMOp, o.ASUMAsyncOp); err != nil {
		return err
	}
	if err := numericRegister(r, key, o.IAMAXOp, vector.IAMAXKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T]) (int, error) {
		b, err := runBLASResult(c, k, "l1_iamax_"+suffix, x, x, 0, 8)
		if err != nil {
			return 0, err
		}
		return int(binary.LittleEndian.Uint64(b)), nil
	})); err != nil {
		return err
	}
	if err := numericRegister(r, key, o.IAMAXAsyncOp, vector.IAMAXIntoKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T], out view.Vector[int64]) error {
		return runNumerical(c, k, "l1_iamax_"+suffix, launchArgs{n: 1, inner: x.Len(), xs: x.Stride()}, nil, bindNumeric(x, inputSlot), bindNumeric(out, outSlot))
	})); err != nil {
		return err
	}
	if view.DTypeOf[T]() == descriptor.Float32 {
		if err := numericRegister(r, key, o.DSDOTOp, vector.MixedDotKernel[T](func(c context.Context, k compute.KernelContext, x, y view.Vector[T]) (float64, error) {
			b, err := runBLASResult(c, k, "l1_dsdot_f32", x, y, 0, 8)
			if err != nil {
				return 0, err
			}
			return blasResultFloat(b), nil
		})); err != nil {
			return err
		}
	}
	if view.DTypeOf[T]() == descriptor.Float32 {
		if err := numericRegister(r, key, o.DSDOTAsyncOp, vector.DSDOTIntoKernel[T](func(c context.Context, k compute.KernelContext, x, y view.Vector[T], out view.Vector[float64]) error {
			return runNumerical(c, k, "l1_dsdot_f32", launchArgs{n: 1, inner: x.Len(), xs: x.Stride(), cs: y.Stride()}, nil, bindNumeric(x, inputSlot), bindNumeric(y, auxSlot), bindNumeric(out, outSlot))
		})); err != nil {
			return err
		}
		if err := numericRegister(r, key, o.SDSDOTAsyncOp, vector.SDSDOTIntoKernel[T](func(c context.Context, k compute.KernelContext, x, y view.Vector[T], out view.Vector[float32], bias float32) error {
			return runNumerical(c, k, "l1_sdsdot_f32", launchArgs{n: 1, inner: x.Len(), xs: x.Stride(), cs: y.Stride(), alpha: float64(bias)}, nil, bindNumeric(x, inputSlot), bindNumeric(y, auxSlot), bindNumeric(out, outSlot))
		})); err != nil {
			return err
		}
	}
	if !view.DTypeOf[T]().IsComplex() {
		return nil
	}
	if err := registerComplexBLASExtensions(r, o, key, suffix); err != nil {
		return err
	}
	if err := numericPair(r, key, o.RealScaleOp, o.RealScaleAsyncOp, vector.RealScaleKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T], a float64) error {
		return runNumerical(c, k, "l1_scale_real_"+suffix, launchArgs{n: x.Len(), ys: x.Stride(), alpha: a}, nil, bindNumeric(x, outSlot))
	})); err != nil {
		return err
	}
	update := func(name string, c context.Context, k compute.KernelContext, y, x view.Vector[T], alpha T) error {
		ar, ai := blasCoefficient(alpha)
		return runNumerical(c, k, "l1_"+name+"_"+suffix, launchArgs{n: y.Len(), ys: y.Stride(), xs: x.Stride(), alpha: ar, offsets: math.Float64bits(ai)}, nil, bindNumeric(y, outSlot), bindNumeric(x, inputSlot))
	}
	if err := numericPair(r, key, o.AXPYOp, o.AXPYAsyncOp, vector.AXPYKernel[T](func(c context.Context, k compute.KernelContext, y, x view.Vector[T], a T) error {
		return update("axpy", c, k, y, x, a)
	})); err != nil {
		return err
	}
	if err := numericPair(r, key, o.ScaleOp, o.ScaleAsyncOp, vector.ScaleKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T], a T) error {
		return update("scale", c, k, x, x, a)
	})); err != nil {
		return err
	}
	if err := numericPair(r, key, o.CopyOp, o.CopyAsyncOp, vector.CopyKernel[T](func(c context.Context, k compute.KernelContext, y, x view.Vector[T]) error {
		return update("copy", c, k, y, x, T(0))
	})); err != nil {
		return err
	}
	if err := numericPair(r, key, o.SwapOp, o.SwapAsyncOp, vector.BinaryKernel[T](func(c context.Context, k compute.KernelContext, y, x view.Vector[T]) error {
		return update("swap", c, k, y, x, T(0))
	})); err != nil {
		return err
	}
	for _, p := range []struct {
		op    dispatch.Operation[vector.DotKernel[T]]
		async dispatch.Operation[vector.DotIntoKernel[T]]
		flags uint64
	}{{o.DotOp, o.DotAsyncOp, 0}, {o.DotConjOp, o.DotConjAsyncOp, 1}} {
		dot := vector.DotKernel[T](func(c context.Context, k compute.KernelContext, x, y view.Vector[T]) (T, error) {
			var zero T
			b, err := runBLASResult(c, k, "l1_dot_"+suffix, x, y, p.flags, view.DTypeOf[T]().Size())
			if err != nil {
				return zero, err
			}
			if len(b) == 8 {
				return any(complex(math.Float32frombits(binary.LittleEndian.Uint32(b)), math.Float32frombits(binary.LittleEndian.Uint32(b[4:])))).(T), nil
			}
			return any(complex(blasResultFloat(b), blasResultFloat(b[8:]))).(T), nil
		})
		if err := numericRegister(r, key, p.op, dot); err != nil {
			return err
		}
		if err := numericRegister(r, key, p.async, vector.DotIntoKernel[T](func(c context.Context, k compute.KernelContext, x, y, out view.Vector[T]) error {
			return runNumerical(c, k, "l1_dot_"+suffix, launchArgs{n: 1, inner: x.Len(), xs: x.Stride(), cs: y.Stride(), flags: p.flags}, nil, bindNumeric(x, inputSlot), bindNumeric(y, auxSlot), bindNumeric(out, outSlot))
		})); err != nil {
			return err
		}
	}
	for _, p := range []struct {
		name  string
		op    dispatch.Operation[vector.NormKernel[T]]
		async dispatch.Operation[vector.NormIntoKernel[T]]
	}{{"norm1", o.Norm1Op, o.Norm1AsyncOp}, {"norm2", o.Norm2Op, o.Norm2AsyncOp}, {"norminf", o.NormInfOp, o.NormInfAsyncOp}} {
		if err := registerNorm(p.name, p.op, p.async); err != nil {
			return err
		}
	}
	return nil
}
