package cuda

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func registerCoreReduction[T vector.Number](r *dispatch.Registry, o reduction.Core[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	for _, p := range []struct {
		name      string
		op, async dispatch.Operation[reduction.ValueKernel[T]]
	}{{"sum", o.SumOp.Sync, o.SumOp.Async}, {"product", o.ProductOp.Sync, o.ProductOp.Async}, {"mean", o.MeanOp.Sync, o.MeanOp.Async}} {
		f := reduction.ValueKernel[T](func(c context.Context, k compute.KernelContext, d, x view.Vector[T], op reduction.ValueKind) error {
			return runNumerical(c, k, "red_"+p.name+"_"+suffix, launchArgs{n: 1, inner: x.Len(), xs: x.Stride(), ys: d.Stride(), cols: int(op)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
		})
		if err := numericPair(r, key, p.op, p.async, f); err != nil {
			return err
		}
	}
	stat := reduction.StatKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[float64], x view.Vector[T], op reduction.StatKind, ddof int) error {
		return runNumerical(c, k, "red_stats_"+suffix, launchArgs{n: 1, inner: x.Len(), xs: x.Stride(), cols: int(op), br: ddof}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
	})
	if err := numericPair(r, key, o.StatOp.Sync, o.StatOp.Async, stat); err != nil {
		return err
	}
	cnt := reduction.CountKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[int64], x view.Vector[T], op reduction.CountKind) error {
		return runNumerical(c, k, "red_count_"+suffix, launchArgs{n: 1, inner: x.Len(), xs: x.Stride(), cols: int(op)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
	})
	if err := numericPair(r, key, o.CountOp.Sync, o.CountOp.Async, cnt); err != nil {
		return err
	}
	ext := reduction.ExtremaKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[T], idx view.Vector[int64], x view.Vector[T], maximum bool) error {
		m := 0
		if maximum {
			m = 1
		}
		return runNumerical(c, k, "red_extrema_"+suffix, launchArgs{n: 1, inner: x.Len(), xs: x.Stride(), cols: m}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(idx, indexSlot))
	})
	return numericPair(r, key, o.ExtremaOp.Sync, o.ExtremaOp.Async, ext)
}
