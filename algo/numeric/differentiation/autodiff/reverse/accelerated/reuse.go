package accelerated

import (
	"context"
	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/compute/view"
)

// allocateValue reuses tape-owned storage by size between generations.
// Temp and ones buffers are separate, as are externally borrowed views.
func (t *TapeOf[T]) allocateValue(ctx context.Context, n int) (view.Vector[T], error) {
	i := t.used[n]
	pool := t.pool[n]
	if i == len(pool) {
		v, err := resident.Alloc[T](ctx, t.w, n)
		if err != nil {
			return v, err
		}
		pool = append(pool, v)
		t.pool[n] = pool
	}
	t.used[n] = i + 1
	return pool[i], nil
}

// Reset drains work and invalidates all old tensors, values and gradient
// views. It retains the private stream, value/adjoint buffers and scratch
// high-water allocations for a fresh dynamic graph. A broken tape must
// be closed rather than reset. Close releases all retained storage.
func (t *TapeOf[T]) Reset(ctx context.Context) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	if err := t.Wait(ctx); err != nil {
		return err
	}
	if err := t.meta.Close(); err != nil {
		return t.fail(err)
	}
	meta, err := resident.New(ctx, t.w.Exec)
	if err != nil {
		return t.fail(err)
	}
	t.meta = meta
	t.graph.Reset()
	t.pending = nil
	clear(t.used)
	t.gradients = nil
	t.ready = false
	t.rng = 0
	return nil
}

// Constant creates a device-filled, non-differentiable matrix.
func (t *TapeOf[T]) Constant(ctx context.Context, rows, cols int, value float64) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	if !finiteCast[T](value) {
		return Tensor{}, autodiff.ErrNonFinite
	}
	r, err := t.allocate(ctx, rows, cols, false, leaf)
	if err != nil {
		return Tensor{}, err
	}
	if err = t.vo.FillAsync(ctx, t.stream, r.value, T(value)); err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r)
}

// Copy records an identity with new storage, useful for mutable external state.
func (t *TapeOf[T]) Copy(ctx context.Context, x Tensor) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	r, err := t.allocate(ctx, a.rows, a.cols, a.active, reshape)
	if err != nil {
		return Tensor{}, err
	}
	if err = t.vo.CopyAsync(ctx, t.stream, r.value, a.value); err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}
