package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func registerScalarAsync[T vector.Number](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, workers int) error {
	dot := func(conj bool) vector.DotIntoKernel[T] {
		f := dotKernel[T](conj, workers)
		return func(c context.Context, k compute.KernelContext, x, y, out view.Vector[T]) error {
			val, err := f(c, k, x, y)
			if err == nil {
				out.Set(0, val)
			}
			return err
		}
	}
	if err := register(r, o.DotAsyncOp, key, dot(false)); err != nil {
		return err
	}
	if err := register(r, o.DotConjAsyncOp, key, dot(true)); err != nil {
		return err
	}
	norm := func(kind normKind) vector.NormIntoKernel[T] {
		f := normKernel[T](kind, workers)
		return func(c context.Context, k compute.KernelContext, x view.Vector[T], out view.Vector[float64]) error {
			val, err := f(c, k, x)
			if err == nil {
				out.Set(0, val)
			}
			return err
		}
	}
	if err := register(r, o.Norm1AsyncOp, key, norm(norm1)); err != nil {
		return err
	}
	if err := register(r, o.Norm2AsyncOp, key, norm(norm2)); err != nil {
		return err
	}
	if err := register(r, o.NormInfAsyncOp, key, norm(normInf)); err != nil {
		return err
	}
	return register(r, o.ScaleByScalarAsyncOp, key, vector.ScaleByScalarKernel[T](func(c context.Context, k compute.KernelContext, x, alpha view.Vector[T]) error {
		return scale(c, k, x, alpha.At(0), workers)
	}))
}
