package cuda

import (
	"context"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/lapack"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// LAPACK status codes correspond to the device enums in lapack/common.cuh.
// Only the four-byte status is transferred; matrix and factor data remain on
// the device. Async status is published at stream/event synchronization.
type lapackStatus struct{}

func (lapackStatus) Error() string { return "compute/backend/cuda: LAPACK failure" }
func (lapackStatus) decodeStatus(code uint32) error {
	switch code {
	case 0:
		return nil
	case 1:
		return lapack.ErrSingular
	case 2:
		return lapack.ErrInvalidPivot
	case 3:
		return lapack.ErrNotPositiveDefinite
	case 4:
		return lapack.ErrNonFinite
	case 5:
		return lapack.ErrRankDeficient
	case 6:
		return lapack.ErrNoConvergence
	default:
		return fmt.Errorf("compute/backend/cuda: unknown LAPACK status %d", code)
	}
}
func lapackArgs[T vector.Number](a, b view.Matrix[T]) launchArgs {
	return launchArgs{n: 1, inner: a.Rows(), cols: a.Cols(), xs: a.RowStride(), rs: a.ColStride(),
		br: b.Rows(), bc: b.Cols(), ys: b.RowStride(), cs: b.ColStride()}
}
func registerLapackPair[F any](r *dispatch.Registry, key dispatch.Key, p lapack.OperationPair[F], f F) error {
	return numericPair(r, key, p.Sync, p.Async, f)
}
func registerLAPACK[T vector.Number](r *dispatch.Registry, o lapack.Operations[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	if err := registerLapackPair(r, key, o.GEQP3Op, lapack.PivotedQRKernel[T](func(c context.Context, k compute.KernelContext, a view.Matrix[T], tau view.Vector[T], piv view.Vector[int64]) error {
		args := lapackArgs(a, a)
		args.br = tau.Stride()
		args.bc = piv.Stride()
		return runNumerical(c, k, "lap_geqp3_"+suffix, args, lapackStatus{}, bindMatrix(a, inputSlot), bindNumeric(tau, offsetSlot), bindNumeric(piv, indexSlot))
	})); err != nil {
		return err
	}
	if err := registerLapackPair(r, key, o.SVDLeastSquaresOp, lapack.SVDLeastSquaresKernel[T](func(c context.Context, k compute.KernelContext, u, vh, b, x view.Matrix[T], sigma view.Vector[float64], rcond float64) error {
		for col := 0; col < x.Cols(); col++ {
			if err := c.Err(); err != nil {
				return err
			}
			bv, err := b.Col(col)
			if err != nil {
				return err
			}
			xv, err := x.Col(col)
			if err != nil {
				return err
			}
			args := launchArgs{n: x.Rows(), inner: u.Rows(), cols: sigma.Len(), xs: u.RowStride(), rs: u.ColStride(), br: vh.RowStride(), bc: vh.ColStride(), ys: xv.Stride(), cs: bv.Stride(), flags: uint64(sigma.Stride()), alpha: rcond}
			if err := runNumerical(c, k, "lap_svd_lstsq_"+suffix, args, nil, bindMatrix(u, inputSlot), bindMatrix(vh, offsetSlot), bindNumeric(bv, auxSlot), bindNumeric(xv, outSlot), bindNumeric(sigma, indexSlot)); err != nil {
				return err
			}
		}
		return nil
	})); err != nil {
		return err
	}
	if err := registerLapackPair(r, numericKey[float64](descriptor.Strided), o.SVDRankOp, lapack.SVDRankKernel(func(c context.Context, k compute.KernelContext, sigma view.Vector[float64], rank view.Vector[int64], rcond float64) error {
		args := launchArgs{n: 1, inner: sigma.Len(), xs: sigma.Stride(), alpha: rcond}
		return runNumerical(c, k, "lap_svd_rank", args, nil, bindNumeric(sigma, inputSlot), bindNumeric(rank, outSlot))
	})); err != nil {
		return err
	}

	for _, p := range []struct {
		name string
		op   lapack.OperationPair[lapack.LUKernel[T]]
	}{
		{"getrf", o.GETRFOp}, {"getrs", o.GETRSOp}, {"gesv", o.GESVOp}, {"getri", o.GETRIOp},
	} {
		f := lapack.LUKernel[T](func(c context.Context, k compute.KernelContext, a, b view.Matrix[T], piv view.Vector[int64], trans linalg.Transpose) error {
			args := lapackArgs(a, b)
			args.indices = uint64(piv.Stride())
			args.flags = uint64(trans)
			return runNumerical(c, k, "lap_"+p.name+"_"+suffix, args, lapackStatus{}, bindMatrix(a, inputSlot), bindMatrix(b, outSlot), bindNumeric(piv, offsetSlot))
		})
		if err := registerLapackPair(r, key, p.op, f); err != nil {
			return err
		}
	}
	for _, p := range []struct {
		name string
		op   lapack.OperationPair[lapack.CholeskyKernel[T]]
	}{
		{"potrf", o.POTRFOp}, {"potrs", o.POTRSOp}, {"posv", o.POSVOp}, {"potri", o.POTRIOp},
	} {
		f := lapack.CholeskyKernel[T](func(c context.Context, k compute.KernelContext, a, b view.Matrix[T], tri linalg.Triangle) error {
			args := lapackArgs(a, b)
			args.flags = uint64(tri)
			return runNumerical(c, k, "lap_"+p.name+"_"+suffix, args, lapackStatus{}, bindMatrix(a, inputSlot), bindMatrix(b, outSlot))
		})
		if err := registerLapackPair(r, key, p.op, f); err != nil {
			return err
		}
	}
	if err := registerLapackPair(r, key, o.TRTRIOp, lapack.TriangularKernel[T](func(c context.Context, k compute.KernelContext, a, b view.Matrix[T], opts linalg.TriangularOptions) error {
		args := lapackArgs(a, b)
		args.flags = uint64(opts.Triangle) | uint64(opts.Diagonal)<<1 | uint64(opts.Trans)<<2
		return runNumerical(c, k, "lap_trtri_"+suffix, args, lapackStatus{}, bindMatrix(a, inputSlot), bindMatrix(b, outSlot))
	})); err != nil {
		return err
	}
	for _, p := range []struct {
		name    string
		op      lapack.OperationPair[lapack.QRKernel[T]]
		checked bool
	}{
		{"geqrf", o.GEQRFOp, true}, {"gelqf", o.GELQFOp, true}, {"orgqr", o.ORGQROp, false},
		{"orglq", o.ORGLQOp, false}, {"ormqr", o.ORMQROp, false}, {"ormlq", o.ORMLQOp, false}, {"gels", o.GELSOp, true},
	} {
		f := lapack.QRKernel[T](func(c context.Context, k compute.KernelContext, a, b view.Matrix[T], tau view.Vector[T], opts lapack.QOptions) error {
			args := lapackArgs(a, b)
			args.indices = uint64(tau.Stride())
			args.flags = uint64(opts.Side) | uint64(opts.Trans)<<2
			var checked error
			if p.checked {
				checked = lapackStatus{}
			}
			return runNumerical(c, k, "lap_"+p.name+"_"+suffix, args, checked, bindMatrix(a, inputSlot), bindMatrix(b, outSlot), bindNumeric(tau, offsetSlot))
		})
		if err := registerLapackPair(r, key, p.op, f); err != nil {
			return err
		}
	}
	if err := registerLapackPair(r, key, o.HEEVOp, lapack.EigenKernel[T](func(c context.Context, k compute.KernelContext, a, z view.Matrix[T], w view.Vector[float64], tri linalg.Triangle, opts lapack.JacobiOptions) error {
		args := lapackArgs(a, z)
		args.alpha = opts.Tolerance
		args.beta = float64(opts.MaxSweeps)
		args.indices = uint64(w.Stride())
		args.flags = uint64(tri)
		return runNumerical(c, k, "lap_heev_"+suffix, args, lapackStatus{}, bindMatrix(a, inputSlot), bindMatrix(z, outSlot), bindNumeric(w, offsetSlot))
	})); err != nil {
		return err
	}
	return registerLapackPair(r, key, o.GESVDOp, lapack.SVDKernel[T](func(c context.Context, k compute.KernelContext, a, u, vh view.Matrix[T], w view.Vector[float64], opts lapack.JacobiOptions) error {
		args := lapackArgs(a, u)
		args.br = vh.RowStride()
		args.bc = vh.ColStride()
		args.flags = uint64(w.Stride())
		args.alpha = opts.Tolerance
		args.beta = float64(opts.MaxSweeps)
		return runNumerical(c, k, "lap_gesvd_"+suffix, args, lapackStatus{}, bindMatrix(a, inputSlot), bindMatrix(u, outSlot), bindMatrix(vh, offsetSlot), bindNumeric(w, indexSlot))
	}))
}
