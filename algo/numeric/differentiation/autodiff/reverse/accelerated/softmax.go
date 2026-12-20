package accelerated

import (
	"context"

	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/compute/ops/tensor"
)

// AddScalar adds a constant to all elements without broadcasting storage.
func (t *TapeOf[T]) AddScalar(ctx context.Context, x Tensor, value float64) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	if !finiteCast[T](value) {
		return Tensor{}, autodiff.ErrNonFinite
	}
	r, err := t.allocate(ctx, a.rows, a.cols, a.active, addScalar)
	if err != nil {
		return Tensor{}, err
	}
	ones, err := t.oneVector(ctx, a.value.Len())
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	if err = t.vo.CopyAsync(ctx, t.stream, r.value, a.value); err != nil {
		return Tensor{}, t.fail(err)
	}
	if err = t.vo.AXPYAsync(ctx, t.stream, r.value, ones, T(value)); err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}

// LogSoftmaxRows uses one stable fused row kernel on the selected backend.
func (t *TapeOf[T]) LogSoftmaxRows(ctx context.Context, x Tensor) (Tensor, error) {
	return t.rowOp(ctx, x, tensor.LogSoftmax, 0)
}
func (t *TapeOf[T]) SoftmaxRows(ctx context.Context, x Tensor) (Tensor, error) {
	z, err := t.LogSoftmaxRows(ctx, x)
	if err != nil {
		return Tensor{}, err
	}
	return t.Exp(ctx, z)
}
