package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func registerSparse[T vector.Number](r *dispatch.Registry, o sparse.Operations[T], key dispatch.Key, workers int) error {
	mv := sparse.SpMVKernel[T](func(ctx context.Context, _ compute.KernelContext, y view.Vector[T], a sparse.CSRMatrix[T], x view.Vector[T], alpha, beta T) error {
		values, _ := a.ValuesView().HostStorage()
		yd, yo := y.HostStorage()
		xd, xo := x.HostStorage()
		ys, xs := y.Stride(), x.Stride()
		return elementwiseBlocks(ctx, y.Len(), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				var sum T
				if alpha != 0 {
					start, end := a.HostRow(i)
					for j := start; j < end; j++ {
						sum += values[j] * xd[xo+a.HostColumn(j)*xs]
					}
				}
				v := alpha * sum
				if beta != 0 {
					v += beta * yd[yo+i*ys]
				}
				yd[yo+i*ys] = v
			}
		})
	})
	for _, op := range []dispatch.Operation[sparse.SpMVKernel[T]]{o.SpMVOp, o.SpMVAsyncOp} {
		if err := register(r, op, key, mv); err != nil {
			return err
		}
	}
	mm := sparse.SpMMKernel[T](func(ctx context.Context, _ compute.KernelContext, y view.Matrix[T], a sparse.CSRMatrix[T], x view.Matrix[T], alpha, beta T) error {
		values, _ := a.ValuesView().HostStorage()
		yd, yo := y.HostStorage()
		xd, xo := x.HostStorage()
		yr, yc, xr, xc := y.RowStride(), y.ColStride(), x.RowStride(), x.ColStride()
		return elementwiseBlocks(ctx, y.NumElements(), workers, func(lo, hi int) {
			for z := lo; z < hi; z++ {
				i, j := z/y.Cols(), z%y.Cols()
				var sum T
				if alpha != 0 {
					start, end := a.HostRow(i)
					for k := start; k < end; k++ {
						sum += values[k] * xd[xo+a.HostColumn(k)*xr+j*xc]
					}
				}
				v := alpha * sum
				if beta != 0 {
					v += beta * yd[yo+i*yr+j*yc]
				}
				yd[yo+i*yr+j*yc] = v
			}
		})
	})
	for _, op := range []dispatch.Operation[sparse.SpMMKernel[T]]{o.SpMMOp, o.SpMMAsyncOp} {
		if err := register(r, op, key, mm); err != nil {
			return err
		}
	}
	return nil
}
