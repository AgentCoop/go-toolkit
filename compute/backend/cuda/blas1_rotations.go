package cuda

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func registerResidentRotations[T vector.Number](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, suffix string) error {
	gen := func(name string, checked error) vector.RotationGeneratorKernel[T] {
		return func(c context.Context, k compute.KernelContext, out, in view.Vector[T]) error {
			return runNumerical(c, k, "l1_"+name+"_"+suffix, launchArgs{n: 1, xs: in.Stride(), ys: out.Stride()}, checked, bindNumeric(out, outSlot), bindNumeric(in, inputSlot))
		}
	}
	app := func(name string) vector.ResidentRotationKernel[T] {
		return func(c context.Context, k compute.KernelContext, x, y, p view.Vector[T]) error {
			return runNumerical(c, k, "l1_"+name+"_"+suffix, launchArgs{n: x.Len(), xs: x.Stride(), ys: y.Stride(), cs: p.Stride()}, nil, bindNumeric(x, inputSlot), bindNumeric(y, outSlot), bindNumeric(p, auxSlot))
		}
	}
	if err := numericPair(r, key, o.ROTGIntoOp.Sync, o.ROTGIntoOp.Async, gen("rotg", nil)); err != nil {
		return err
	}
	if err := numericPair(r, key, o.ROTFromOp.Sync, o.ROTFromOp.Async, app("rot_from")); err != nil {
		return err
	}
	if view.DTypeOf[T]().IsComplex() {
		return nil
	}
	if err := numericPair(r, key, o.ROTMGIntoOp.Sync, o.ROTMGIntoOp.Async, gen("rotmg", vector.ErrRotation)); err != nil {
		return err
	}
	return numericPair(r, key, o.ROTMFromOp.Sync, o.ROTMFromOp.Async, app("rotm_from"))
}
