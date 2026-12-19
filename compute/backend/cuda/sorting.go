package cuda

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/sorting"
	"go-toolkit/compute/view"
)

func sortPass[T view.Scalar](c context.Context, k compute.KernelContext, name string, d, x view.Vector[T], width int, order sorting.Order) error {
	return runNumerical(c, k, name, launchArgs{n: d.Len(), xs: x.Stride(), ys: d.Stride(), inner: width, cols: int(order)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
}
func registerSorting[T sorting.Ordered](r *dispatch.Registry, o sorting.Operations[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	f := sorting.SortKernel[T](func(c context.Context, k compute.KernelContext, d, x, tmp view.Vector[T], order sorting.Order) error {
		name := "sort_values_" + suffix
		if d.Alias(x) != view.ExactAlias {
			if err := sortPass(c, k, name, d, x, 0, order); err != nil {
				return err
			}
		}
		src, out := d, tmp
		n := d.Len()
		flipped := false
		for width := 1; width < n; {
			if err := sortPass(c, k, name, out, src, width, order); err != nil {
				return err
			}
			src, out = out, src
			flipped = !flipped
			if width >= n-width {
				break
			}
			width *= 2
		}
		if flipped {
			return sortPass(c, k, name, d, src, 0, order)
		}
		return c.Err()
	})
	if err := numericPair(r, key, o.SortOp.Sync, o.SortOp.Async, f); err != nil {
		return err
	}
	a := sorting.ArgsortKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[int64], x view.Vector[T], tmp view.Vector[int64], order sorting.Order) error {
		pass := func(dst, src view.Vector[int64], width int) error {
			return runNumerical(c, k, "sort_indices_"+suffix, launchArgs{n: d.Len(), xs: x.Stride(), ys: dst.Stride(), rs: src.Stride(), inner: width, cols: int(order)}, nil, bindNumeric(dst, outSlot), bindNumeric(x, inputSlot), bindNumeric(src, auxSlot))
		}
		if err := pass(d, d, 0); err != nil {
			return err
		}
		src, out := d, tmp
		n := d.Len()
		flipped := false
		for width := 1; width < n; {
			if err := pass(out, src, width); err != nil {
				return err
			}
			src, out = out, src
			flipped = !flipped
			if width >= n-width {
				break
			}
			width *= 2
		}
		if flipped {
			return sortPass(c, k, "sort_values_i64", d, src, 0, order)
		}
		return c.Err()
	})
	return numericPair(r, key, o.ArgsortOp.Sync, o.ArgsortOp.Async, a)
}
