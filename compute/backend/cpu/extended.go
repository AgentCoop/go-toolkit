package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func registerExtended[T vector.Number](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, workers int) error {
	fill := vector.ScaleKernel[T](func(c context.Context, _ compute.KernelContext, x view.Vector[T], value T) error {
		d, off := x.HostStorage()
		stride := x.Stride()
		return elementwiseBlocks(c, x.Len(), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				d[off+i*stride] = value
			}
		})
	})
	for _, op := range []dispatch.Operation[vector.ScaleKernel[T]]{o.FillOp, o.FillAsyncOp} {
		if err := register(r, op, key, fill); err != nil {
			return err
		}
	}
	axpby := vector.AXPBYKernel[T](func(c context.Context, _ compute.KernelContext, y, x view.Vector[T], alpha, beta T) error {
		yd, yo := y.HostStorage()
		xd, xo := x.HostStorage()
		ys, xs := y.Stride(), x.Stride()
		return elementwiseBlocks(c, y.Len(), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				yi, xi := yo+i*ys, xo+i*xs
				yd[yi] = alpha*xd[xi] + beta*yd[yi]
			}
		})
	})
	for _, op := range []dispatch.Operation[vector.AXPBYKernel[T]]{o.AXPBYOp, o.AXPBYAsyncOp} {
		if err := register(r, op, key, axpby); err != nil {
			return err
		}
	}
	for _, item := range []struct {
		ops  []dispatch.Operation[vector.BinaryKernel[T]]
		kind int
	}{
		{[]dispatch.Operation[vector.BinaryKernel[T]]{o.AddOp, o.AddAsyncOp}, 0},
		{[]dispatch.Operation[vector.BinaryKernel[T]]{o.SubOp, o.SubAsyncOp}, 1},
		{[]dispatch.Operation[vector.BinaryKernel[T]]{o.MulOp, o.MulAsyncOp}, 2},
		{[]dispatch.Operation[vector.BinaryKernel[T]]{o.DivOp, o.DivAsyncOp}, 3},
		{[]dispatch.Operation[vector.BinaryKernel[T]]{o.SwapOp, o.SwapAsyncOp}, 4},
	} {
		fn := vector.BinaryKernel[T](func(c context.Context, _ compute.KernelContext, y, x view.Vector[T]) error {
			yd, yo := y.HostStorage()
			xd, xo := x.HostStorage()
			ys, xs := y.Stride(), x.Stride()
			return elementwiseBlocks(c, y.Len(), workers, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					yi, xi := yo+i*ys, xo+i*xs
					switch item.kind {
					case 0:
						yd[yi] += xd[xi]
					case 1:
						yd[yi] -= xd[xi]
					case 2:
						yd[yi] *= xd[xi]
					case 3:
						yd[yi] /= xd[xi]
					case 4:
						yd[yi], xd[xi] = xd[xi], yd[yi]
					}
				}
			})
		})
		for _, op := range item.ops {
			if err := register(r, op, key, fn); err != nil {
				return err
			}
		}
	}
	if err := register(r, o.AXPYByScalarAsyncOp, key, vector.AXPYByScalarKernel[T](func(c context.Context, k compute.KernelContext, y, x, a view.Vector[T]) error {
		return axpy(c, k, y, x, a.At(0), workers)
	})); err != nil {
		return err
	}
	sum := vector.SumKernel[T](func(c context.Context, _ compute.KernelContext, x view.Vector[T]) (T, error) {
		d, off := x.HostStorage()
		stride := x.Stride()
		return reduceBlocks(c, x.Len(), workers, func(s *T, lo, hi int) {
			v := *s
			for i := lo; i < hi; i++ {
				v += d[off+i*stride]
			}
			*s = v
		}, func(a *T, b T) { *a += b })
	})
	if err := register(r, o.SumOp, key, sum); err != nil {
		return err
	}
	return register(r, o.SumAsyncOp, key, vector.SumIntoKernel[T](func(c context.Context, k compute.KernelContext, x, out view.Vector[T]) error {
		v, err := sum(c, k, x)
		if err == nil {
			out.Set(0, v)
		}
		return err
	}))
}
