package cuda

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func registerExtended[T realNumber](r *dispatch.Registry, key dispatch.Key, o vector.Operations[T], suffix string) error {
	fill := vector.ScaleKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T], a T) error {
		return runVector(c, k, "fill_"+suffix, x, x, a)
	})
	for _, op := range []dispatch.Operation[vector.ScaleKernel[T]]{o.FillOp, o.FillAsyncOp} {
		if err := register(r, op, key, fill); err != nil {
			return err
		}
	}
	axpby := vector.AXPBYKernel[T](func(c context.Context, k compute.KernelContext, y, x view.Vector[T], a, b T) error {
		return runVectorExtended(c, k, "axpby_"+suffix, y, x, a, b, nil)
	})
	for _, op := range []dispatch.Operation[vector.AXPBYKernel[T]]{o.AXPBYOp, o.AXPBYAsyncOp} {
		if err := register(r, op, key, axpby); err != nil {
			return err
		}
	}
	for _, item := range []struct {
		name string
		ops  []dispatch.Operation[vector.BinaryKernel[T]]
	}{
		{"add", []dispatch.Operation[vector.BinaryKernel[T]]{o.AddOp, o.AddAsyncOp}},
		{"sub", []dispatch.Operation[vector.BinaryKernel[T]]{o.SubOp, o.SubAsyncOp}},
		{"mul", []dispatch.Operation[vector.BinaryKernel[T]]{o.MulOp, o.MulAsyncOp}},
		{"div", []dispatch.Operation[vector.BinaryKernel[T]]{o.DivOp, o.DivAsyncOp}},
		{"swap", []dispatch.Operation[vector.BinaryKernel[T]]{o.SwapOp, o.SwapAsyncOp}},
	} {
		fn := vector.BinaryKernel[T](func(c context.Context, k compute.KernelContext, y, x view.Vector[T]) error {
			return runVector(c, k, item.name+"_"+suffix, y, x, 0)
		})
		for _, op := range item.ops {
			if err := register(r, op, key, fn); err != nil {
				return err
			}
		}
	}
	if err := register(r, o.AXPYByScalarAsyncOp, key, vector.AXPYByScalarKernel[T](func(c context.Context, k compute.KernelContext, y, x, a view.Vector[T]) error {
		return runVectorExtended(c, k, "axpy_scalar_"+suffix, y, x, 0, 0, &a)
	})); err != nil {
		return err
	}
	if err := register(r, o.SumOp, key, vector.SumKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T]) (T, error) {
		v, err := runReduction(c, k, x, x, reduceSum, suffix)
		return T(v), err
	})); err != nil {
		return err
	}
	return register(r, o.SumAsyncOp, key, vector.SumIntoKernel[T](func(c context.Context, k compute.KernelContext, x, out view.Vector[T]) error {
		return runReductionAsync(c, k, x, x, out, reduceSum, suffix)
	}))
}
