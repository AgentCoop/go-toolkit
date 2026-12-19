package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func registerLinalg[T vector.Number](r *dispatch.Registry, o linalg.Operations[T], key dispatch.Key, workers int) error {
	gemv := linalg.GEMVKernel[T](func(ctx context.Context, _ compute.KernelContext, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T) error {
		yd, yo := y.HostStorage()
		ad, ao := a.HostStorage()
		xd, xo := x.HostStorage()
		ys, rs, cs, xs := y.Stride(), a.RowStride(), a.ColStride(), x.Stride()
		return elementwiseBlocks(ctx, y.Len(), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				var sum T
				if alpha != 0 {
					for j := 0; j < a.Cols(); j++ {
						sum += ad[ao+i*rs+j*cs] * xd[xo+j*xs]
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
	for _, op := range []dispatch.Operation[linalg.GEMVKernel[T]]{o.GEMVOp, o.GEMVAsyncOp} {
		if err := register(r, op, key, gemv); err != nil {
			return err
		}
	}
	gemm := linalg.GEMMKernel[T](func(ctx context.Context, _ compute.KernelContext, c, a, b view.Matrix[T], alpha, beta T) error {
		cd, co := c.HostStorage()
		ad, ao := a.HostStorage()
		bd, bo := b.HostStorage()
		cr, cc, ar, ac, br, bc := c.RowStride(), c.ColStride(), a.RowStride(), a.ColStride(), b.RowStride(), b.ColStride()
		return elementwiseBlocks(ctx, c.NumElements(), workers, func(lo, hi int) {
			for z := lo; z < hi; z++ {
				i, j := z/c.Cols(), z%c.Cols()
				var sum T
				if alpha != 0 {
					for k := 0; k < a.Cols(); k++ {
						sum += ad[ao+i*ar+k*ac] * bd[bo+k*br+j*bc]
					}
				}
				v := alpha * sum
				if beta != 0 {
					v += beta * cd[co+i*cr+j*cc]
				}
				cd[co+i*cr+j*cc] = v
			}
		})
	})
	for _, op := range []dispatch.Operation[linalg.GEMMKernel[T]]{o.GEMMOp, o.GEMMAsyncOp} {
		if err := register(r, op, key, gemm); err != nil {
			return err
		}
	}
	ger := linalg.GERKernel[T](func(ctx context.Context, _ compute.KernelContext, a view.Matrix[T], x, y view.Vector[T], alpha T) error {
		ad, ao := a.HostStorage()
		xd, xo := x.HostStorage()
		yd, yo := y.HostStorage()
		ar, ac, xs, ys := a.RowStride(), a.ColStride(), x.Stride(), y.Stride()
		return elementwiseBlocks(ctx, a.NumElements(), workers, func(lo, hi int) {
			for z := lo; z < hi; z++ {
				i, j := z/a.Cols(), z%a.Cols()
				ad[ao+i*ar+j*ac] += alpha * xd[xo+i*xs] * yd[yo+j*ys]
			}
		})
	})
	for _, op := range []dispatch.Operation[linalg.GERKernel[T]]{o.GEROp, o.GERAsyncOp} {
		if err := register(r, op, key, ger); err != nil {
			return err
		}
	}
	if err := registerTriangular(r, o, key, workers); err != nil {
		return err
	}
	if err := registerLevel2(r, o, key, workers); err != nil {
		return err
	}
	return registerLevel3(r, o, key, workers)
}

func registerTriangular[T vector.Number](r *dispatch.Registry, o linalg.Operations[T], key dispatch.Key, workers int) error {
	checkDiagonal := func(ctx context.Context, a view.Matrix[T], unit bool) error {
		if unit {
			return ctx.Err()
		}
		for i := 0; i < a.Rows(); i++ {
			if i%vectorChunk == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if a.At(i, i) == 0 {
				return linalg.ErrSingular
			}
		}
		return nil
	}
	solve := func(ctx context.Context, a view.Matrix[T], data []T, off, stride int, triangle linalg.Triangle, unit bool) error {
		n := a.Rows()
		for step := 0; step < n; step++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			i := step
			lo, hi := 0, i
			if triangle == linalg.Upper {
				i = n - 1 - step
				lo, hi = i+1, n
			}
			sum := data[off+i*stride]
			for j := lo; j < hi; j++ {
				sum -= a.At(i, j) * data[off+j*stride]
			}
			if !unit {
				sum /= a.At(i, i)
			}
			data[off+i*stride] = sum
		}
		return nil
	}
	trsv := linalg.TRSVKernel[T](func(c context.Context, _ compute.KernelContext, x view.Vector[T], a view.Matrix[T], triangle linalg.Triangle, unit bool) error {
		if err := checkDiagonal(c, a, unit); err != nil {
			return err
		}
		d, off := x.HostStorage()
		return solve(c, a, d, off, x.Stride(), triangle, unit)
	})
	for _, op := range []dispatch.Operation[linalg.TRSVKernel[T]]{o.TRSVOp, o.TRSVAsyncOp} {
		if err := register(r, op, key, trsv); err != nil {
			return err
		}
	}
	trsm := linalg.TRSMKernel[T](func(c context.Context, _ compute.KernelContext, x, a view.Matrix[T], triangle linalg.Triangle, unit bool) error {
		if err := checkDiagonal(c, a, unit); err != nil {
			return err
		}
		d, off := x.HostStorage()
		// Each right-hand side can be solved independently.
		for j := 0; j < x.Cols(); j++ {
			if err := solve(c, a, d, off+j*x.ColStride(), x.RowStride(), triangle, unit); err != nil {
				return err
			}
		}
		return nil
	})
	for _, op := range []dispatch.Operation[linalg.TRSMKernel[T]]{o.TRSMOp, o.TRSMAsyncOp} {
		if err := register(r, op, key, trsm); err != nil {
			return err
		}
	}
	return nil
}
