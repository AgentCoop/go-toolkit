package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/sorting"
	"go-toolkit/compute/view"
)

// lessSort defines a stable ascending/descending order, with all NaNs last.
func lessSort[T sorting.Ordered](a, b T, o sorting.Order) bool {
	if a != a {
		return false
	}
	if b != b {
		return true
	}
	if o == sorting.Descending {
		return a > b
	}
	return a < b
}
func mergeSortViews[T view.Scalar](c context.Context, d, tmp view.Vector[T], less func(T, T) bool) error {
	src, out := d, tmp
	n := d.Len()
	flipped := false
	for width := 1; width < n; {
		for left := 0; left < n; {
			if err := c.Err(); err != nil {
				return err
			}
			mid := left + min(width, n-left)
			right := mid + min(width, n-mid)
			i, j := left, mid
			for k := left; k < right; k++ {
				if k%vectorChunk == 0 {
					if err := c.Err(); err != nil {
						return err
					}
				}
				if j >= right || i < mid && !less(src.At(j), src.At(i)) {
					out.Set(k, src.At(i))
					i++
				} else {
					out.Set(k, src.At(j))
					j++
				}
			}
			left = right
		}
		src, out = out, src
		flipped = !flipped
		if width >= n-width {
			break
		}
		width *= 2
	}
	if flipped {
		for i := 0; i < n; i++ {
			if i%vectorChunk == 0 {
				if err := c.Err(); err != nil {
					return err
				}
			}
			d.Set(i, src.At(i))
		}
	}
	return c.Err()
}
func registerSorting[T sorting.Ordered](r *dispatch.Registry, o sorting.Operations[T]) error {
	key := numericKey[T](descriptor.Strided)
	f := sorting.SortKernel[T](func(c context.Context, _ compute.KernelContext, d, x, tmp view.Vector[T], order sorting.Order) error {
		if d.Alias(x) != view.ExactAlias {
			for i := 0; i < x.Len(); i++ {
				if i%vectorChunk == 0 {
					if err := c.Err(); err != nil {
						return err
					}
				}
				d.Set(i, x.At(i))
			}
		}
		return mergeSortViews(c, d, tmp, func(a, b T) bool { return lessSort(a, b, order) })
	})
	if err := registerPair(r, key, o.SortOp.Sync, o.SortOp.Async, f); err != nil {
		return err
	}
	a := sorting.ArgsortKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[int64], x view.Vector[T], tmp view.Vector[int64], order sorting.Order) error {
		for i := 0; i < x.Len(); i++ {
			if i%vectorChunk == 0 {
				if err := c.Err(); err != nil {
					return err
				}
			}
			d.Set(i, int64(i))
		}
		return mergeSortViews(c, d, tmp, func(a, b int64) bool { return lessSort(x.At(int(a)), x.At(int(b)), order) })
	})
	return registerPair(r, key, o.ArgsortOp.Sync, o.ArgsortOp.Async, a)
}
