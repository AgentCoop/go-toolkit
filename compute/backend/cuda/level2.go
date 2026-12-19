package cuda

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

func level2Flags(p linalg.Level2Params) uint64 {
	flags := uint64(p.Kind)<<4 | uint64(p.Storage)<<6
	if p.Triangle == linalg.Upper {
		flags |= 1
	}
	if p.Diagonal == linalg.Unit {
		flags |= 2
	}
	if p.Trans != linalg.NoTrans {
		flags |= 4
	}
	if p.Trans == linalg.ConjTrans {
		flags |= 8
	}
	if p.Rank2 {
		flags |= 256
	}
	if p.ConjRank {
		flags |= 512
	}
	if p.Solve {
		flags |= 1024
	}
	return flags
}
func level2Kernel[T vector.Number](name, suffix string) linalg.Level2Kernel[T] {
	return func(ctx context.Context, k compute.KernelContext, a view.Matrix[T], x, y view.Vector[T], alpha, beta T, p linalg.Level2Params) error {
		ar, ai := blasCoefficient(alpha)
		br, bi := blasCoefficient(beta)
		args := launchArgs{n: y.Len(), ys: y.Stride(), xs: a.RowStride(), rs: a.ColStride(), cs: x.Stride(), inner: p.Rows, cols: p.Cols, br: p.KL, bc: p.KU, alpha: ar, beta: br, offsets: math.Float64bits(ai), indices: math.Float64bits(bi), flags: level2Flags(p)}
		bindings := []numericBinding{bindMatrix(a, inputSlot), bindNumeric(y, outSlot)}
		var checked error
		entry := name
		if name == "trmv" {
			if y.Len() != 0 {
				args.n = 1
			}
			if p.Solve {
				entry = "trsv"
				checked = linalg.ErrSingular
			}
		} else {
			bindings = append(bindings, bindNumeric(x, auxSlot))
			if name == "rank" {
				args.n = p.Cols
				if p.Rows == 0 {
					args.n = 0
				}
			}
		}
		return runNumerical(ctx, k, "l2_"+entry+"_"+suffix, args, checked, bindings...)
	}
}
func registerLevel2[T vector.Number](r *dispatch.Registry, o linalg.Operations[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	mv, tri, rank := level2Kernel[T]("matvec", suffix), level2Kernel[T]("trmv", suffix), level2Kernel[T]("rank", suffix)
	for _, p := range []struct {
		op, async dispatch.Operation[linalg.Level2Kernel[T]]
		f         linalg.Level2Kernel[T]
	}{
		{o.MatVecOp, o.MatVecAsyncOp, mv}, {o.TriVecOp, o.TriVecAsyncOp, tri}, {o.RankUpdateOp, o.RankUpdateAsyncOp, rank},
	} {
		if err := numericPair(r, key, p.op, p.async, p.f); err != nil {
			return err
		}
	}
	// Complex legacy Level 2 operations previously lacked CUDA candidates.
	if view.DTypeOf[T]().IsComplex() {
		gemv := linalg.GEMVKernel[T](func(c context.Context, k compute.KernelContext, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T) error {
			return mv(c, k, a, x, y, alpha, beta, linalg.Level2Params{Rows: a.Rows(), Cols: a.Cols()})
		})
		if err := numericPair(r, key, o.GEMVOp, o.GEMVAsyncOp, gemv); err != nil {
			return err
		}
		ger := linalg.GERKernel[T](func(c context.Context, k compute.KernelContext, a view.Matrix[T], x, y view.Vector[T], alpha T) error {
			return rank(c, k, a, x, y, alpha, T(0), linalg.Level2Params{Rows: a.Rows(), Cols: a.Cols()})
		})
		if err := numericPair(r, key, o.GEROp, o.GERAsyncOp, ger); err != nil {
			return err
		}
		solve := linalg.TRSVKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T], a view.Matrix[T], t linalg.Triangle, unit bool) error {
			p := linalg.Level2Params{Kind: linalg.Triangular, Rows: a.Rows(), Cols: a.Cols(), Triangle: t, Solve: true}
			if unit {
				p.Diagonal = linalg.Unit
			}
			return tri(c, k, a, x, x, T(1), T(0), p)
		})
		if err := numericPair(r, key, o.TRSVOp, o.TRSVAsyncOp, solve); err != nil {
			return err
		}
	}
	return nil
}
