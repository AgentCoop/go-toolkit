package cuda

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/tensor"
	"go-toolkit/compute/view"
)

func registerTensor[T realNumber](r *dispatch.Registry, o tensor.Operations[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	f32 := view.DTypeOf[T]() == descriptor.Float32
	m := tensor.MapKernel[T](func(c context.Context, k compute.KernelContext, d, x view.Vector[T], indices view.Vector[int32]) error {
		return runNumerical(c, k, "tensor_map_"+suffix, launchArgs{n: d.Len(), inner: x.Len(), f32: f32}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(indices, indexSlot))
	})
	if err := numericPair(r, key, o.MapOp.Sync, o.MapOp.Async, m); err != nil {
		return err
	}
	adj := tensor.AdjointKernel[T](func(c context.Context, k compute.KernelContext, d, x view.Vector[T], offsets, indices view.Vector[int32]) error {
		return runNumerical(c, k, "tensor_map_adjoint_"+suffix, launchArgs{n: d.Len(), inner: x.Len(), cols: indices.Len(), f32: f32}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(offsets, offsetSlot), bindNumeric(indices, indexSlot))
	})
	if err := numericPair(r, key, o.AdjointOp.Sync, o.AdjointOp.Async, adj); err != nil {
		return err
	}
	row := tensor.RowKernel[T](func(c context.Context, k compute.KernelContext, d, x view.Vector[T], cols int, kind tensor.RowKind, eps T) error {
		return runNumerical(c, k, "tensor_rows_"+suffix, tensorRowArgs(x.Len()/cols, cols, kind, float64(eps), f32), nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
	})
	if err := numericPair(r, key, o.RowsOp.Sync, o.RowsOp.Async, row); err != nil {
		return err
	}
	back := tensor.RowBackKernel[T](func(c context.Context, k compute.KernelContext, d, x, g view.Vector[T], cols int, kind tensor.RowKind, eps T) error {
		return runNumerical(c, k, "tensor_rows_backward_"+suffix, tensorRowArgs(x.Len()/cols, cols, kind, float64(eps), f32), nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(g, auxSlot))
	})
	if err := numericPair(r, key, o.RowsBackOp.Sync, o.RowsBackOp.Async, back); err != nil {
		return err
	}
	mask := tensor.MaskKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[T], p T, seed uint64) error {
		return runNumerical(c, k, "tensor_dropout_mask_"+suffix, launchArgs{n: d.Len(), alpha: float64(p), offsets: seed, f32: f32}, nil, bindNumeric(d, outSlot))
	})
	return numericPair(r, key, o.DropoutMaskOp.Sync, o.DropoutMaskOp.Async, mask)
}

// Short rows use one thread each; wide rows use an entire native 256-thread block.
func tensorRowArgs(rows, cols int, kind tensor.RowKind, eps float64, f32 bool) launchArgs {
	a := launchArgs{n: rows, cols: cols, inner: int(kind), alpha: eps, f32: f32}
	if cols >= 64 {
		a.br = rows
		a.n = min(rows, 65535) * reductionThreads
	}
	return a
}
