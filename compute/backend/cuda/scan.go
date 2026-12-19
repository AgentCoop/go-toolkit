package cuda

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/scan"
	"go-toolkit/compute/view"
)

func registerScan[T scan.Number](r *dispatch.Registry, o scan.Operations[T], suffix string) error {
	f := scan.Kernel[T](func(c context.Context, k compute.KernelContext, d, x view.Vector[T], heads view.Vector[int32], seg bool, opts scan.Options) error {
		args := launchArgs{n: 1, inner: x.Len(), xs: x.Stride(), ys: d.Stride(), cols: int(opts.Kind), br: int(opts.Mode)}
		binds := []numericBinding{bindNumeric(d, outSlot), bindNumeric(x, inputSlot)}
		if seg {
			args.bc = 1
			args.rs = heads.Stride()
			binds = append(binds, bindNumeric(heads, indexSlot))
		}
		return runNumerical(c, k, "prefix_scan_"+suffix, args, nil, binds...)
	})
	return numericPair(r, numericKey[T](descriptor.Strided), o.Op.Sync, o.Op.Async, f)
}
