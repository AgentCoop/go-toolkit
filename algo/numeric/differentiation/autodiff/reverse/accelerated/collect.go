package accelerated

import (
	"context"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// CopyGradients packs active tensors' adjoints in order into a caller-owned
// vector. Disconnected active tensors contribute zeros. The destination
// must be disjoint from all gradient source storage. All work finishes
// before returning, so another execution stream may consume the result.
func (t *TapeOf[T]) CopyGradients(ctx context.Context, dst view.Vector[T], xs []Tensor) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	if !t.ready {
		return autodiff.ErrNoGradient
	}
	if err := dst.ValidateFor(t.w.Exec); err != nil {
		return err
	}
	if !dst.IsContiguous() || dst.MaySelfOverlap() {
		return autodiff.ErrDimension
	}
	n := 0
	records := make([]*record[T], len(xs))
	for i, x := range xs {
		r, err := t.get(x)
		if err != nil {
			return err
		}
		if !r.active {
			return autodiff.ErrNoGradient
		}
		if r.value.Len() > dst.Len()-n {
			return autodiff.ErrDimension
		}
		if r.gradValid && dst.Alias(r.grad) != view.Disjoint {
			return vector.ErrAliasing
		}
		n += r.value.Len()
		records[i] = r
	}
	if n != dst.Len() {
		return autodiff.ErrDimension
	}
	off := 0
	for _, r := range records {
		d, err := dst.Slice(off, off+r.value.Len())
		if err != nil {
			return t.fail(err)
		}
		if r.gradValid {
			err = t.vo.CopyAsync(ctx, t.stream, d, r.grad)
		} else {
			err = t.vo.FillAsync(ctx, t.stream, d, 0)
		}
		if err != nil {
			return t.fail(err)
		}
		off += r.value.Len()
	}
	return t.Wait(ctx)
}
