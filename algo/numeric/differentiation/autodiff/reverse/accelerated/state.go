package accelerated

import (
	"context"
	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/compute/view"
)

type blendUpdate[T Real] struct {
	dst, src view.Vector[T]
	decay    T
}

// StageBlendInto queues a non-differentiable state update:
// dst = decay*dst+(1-decay)*x. Destination must remain live until CommitState
// or tape disposal. Backward commits automatically after finite validation;
// Reset and Close discard any uncommitted updates.
func (t *TapeOf[T]) StageBlendInto(ctx context.Context, dst view.Vector[T], x Tensor, decay float64) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	a, err := t.get(x)
	if err != nil {
		return err
	}
	if !(decay >= 0 && decay <= 1) || dst.Len() != a.value.Len() || !dst.IsContiguous() || dst.Alias(a.value) != view.Disjoint {
		return autodiff.ErrDimension
	}
	if err = dst.ValidateFor(t.w.Exec); err != nil {
		return err
	}
	t.pending = append(t.pending, blendUpdate[T]{dst, a.value, T(decay)})
	return nil
}

// CommitState validates every staged source and applies updates in recording
// order. Call explicitly for forward-only training. Validation errors leave
// running state unchanged; subsequent device errors are not transactional.
func (t *TapeOf[T]) CommitState(ctx context.Context) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	n := len(t.pending)
	if n == 0 {
		return nil
	}
	if t.flags.Len() < n {
		v, err := resident.Alloc[int64](ctx, t.w, n)
		if err != nil {
			return t.fail(err)
		}
		t.flags = v
	}
	flags, err := t.flags.Slice(0, n)
	if err != nil {
		return t.fail(err)
	}
	for i, u := range t.pending {
		if err = u.dst.ValidateFor(t.w.Exec); err != nil {
			return t.fail(err)
		}
		d, _ := flags.Slice(i, i+1)
		if err = t.ro.AllFiniteAsync(ctx, t.stream, d, u.src); err != nil {
			return t.fail(err)
		}
	}
	if err = t.stream.Synchronize(ctx); err != nil {
		return t.fail(err)
	}
	status, err := resident.Download(ctx, t.w, flags)
	if err != nil {
		return t.fail(err)
	}
	for _, v := range status {
		if v != 1 {
			return t.fail(autodiff.ErrNonFinite)
		}
	}
	for _, u := range t.pending {
		if err = t.vo.ScaleAsync(ctx, t.stream, u.dst, u.decay); err != nil {
			return t.fail(err)
		}
		if err = t.vo.AXPYAsync(ctx, t.stream, u.dst, u.src, 1-u.decay); err != nil {
			return t.fail(err)
		}
	}
	if err = t.stream.Synchronize(ctx); err != nil {
		return t.fail(err)
	}
	t.pending = nil
	return nil
}
