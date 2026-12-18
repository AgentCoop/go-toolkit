package cuda

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/view"
)

func registerSparse[T realNumber](r *dispatch.Registry, o sparse.Operations[T], key dispatch.Key, suffix string) error {
	mv := sparse.SpMVKernel[T](func(c context.Context, k compute.KernelContext, y view.Vector[T], a sparse.CSRMatrix[T], x view.Vector[T], alpha, beta T) error {
		offsets, indices, ok := a.DeviceStructure()
		if !ok {
			return backend.ErrUnsupportedCapability
		}
		return runDense[T](c, k, "spmv_"+suffix, y, x, a.ValuesView(), launchArgs{n: y.Len(), ys: y.Stride(), xs: x.Stride(), alpha: float64(alpha), beta: float64(beta)}, offsets, indices)
	})
	for _, op := range []dispatch.Operation[sparse.SpMVKernel[T]]{o.SpMVOp, o.SpMVAsyncOp} {
		if err := register(r, op, key, mv); err != nil {
			return err
		}
	}
	mm := sparse.SpMMKernel[T](func(c context.Context, k compute.KernelContext, y view.Matrix[T], a sparse.CSRMatrix[T], x view.Matrix[T], alpha, beta T) error {
		offsets, indices, ok := a.DeviceStructure()
		if !ok {
			return backend.ErrUnsupportedCapability
		}
		return runDense[T](c, k, "spmm_"+suffix, y, x, a.ValuesView(), launchArgs{n: y.NumElements(), ys: y.RowStride(), cs: y.ColStride(), xs: x.RowStride(), rs: x.ColStride(), cols: y.Cols(), alpha: float64(alpha), beta: float64(beta)}, offsets, indices)
	})
	for _, op := range []dispatch.Operation[sparse.SpMMKernel[T]]{o.SpMMOp, o.SpMMAsyncOp} {
		if err := register(r, op, key, mm); err != nil {
			return err
		}
	}
	return nil
}
