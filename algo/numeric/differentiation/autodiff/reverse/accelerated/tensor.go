package accelerated

import (
	"context"
	"math"

	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/compute/ops/tensor"
)

// Reshape is a differentiable, zero-copy reinterpretation of contiguous data.
func (t *TapeOf[T]) Reshape(ctx context.Context, x Tensor, rows, cols int) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	if !shape(rows, cols) || rows*cols != a.value.Len() {
		return Tensor{}, autodiff.ErrDimension
	}
	if rows == a.rows && cols == a.cols {
		return x, nil
	}
	return t.makeRecord(ctx, &record[T]{value: a.value, rows: rows, cols: cols, active: a.active, op: reshape}, x)
}

// SliceFlat selects a contiguous range in row-major storage, without copying.
func (t *TapeOf[T]) SliceFlat(ctx context.Context, x Tensor, start, rows, cols int) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	if !shape(rows, cols) || start < 0 || start > a.value.Len() || rows*cols > a.value.Len()-start {
		return Tensor{}, autodiff.ErrDimension
	}
	v, err := a.value.Slice(start, start+rows*cols)
	if err != nil {
		return Tensor{}, err
	}
	return t.makeRecord(ctx, &record[T]{value: v, rows: rows, cols: cols, active: a.active, op: sliceFlat, start: start}, x)
}

// Remap materializes a caller-supplied index plan. -1 denotes a zero pad.
// Index metadata is uploaded once for this node, never numerical values.
// A reverse CSR plan accumulates repeated reads deterministically.
func (t *TapeOf[T]) Remap(ctx context.Context, x Tensor, rows, cols int, indices []int32) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	n := a.value.Len()
	if !shape(rows, cols) || len(indices) != rows*cols || len(indices) > math.MaxInt32 || n >= math.MaxInt32 {
		return Tensor{}, autodiff.ErrDimension
	}
	for _, j := range indices {
		if j < -1 || int(j) >= n {
			return Tensor{}, autodiff.ErrDimension
		}
	}
	r, err := t.allocate(ctx, rows, cols, a.active, remap)
	if err != nil {
		return Tensor{}, err
	}
	plan, err := t.planRemap(ctx, n, indices, a.active)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	r.offsets, r.indices = plan.offsets, plan.reverse
	m := plan.forward
	if err = t.to.MapAsync(ctx, t.stream, r.value, a.value, m); err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}

// SliceCols selects the same feature interval in each sample.
func (t *TapeOf[T]) SliceCols(ctx context.Context, x Tensor, start, end int) (Tensor, error) {
	if err := t.Validate(ctx, x); err != nil {
		return Tensor{}, err
	}
	if start < 0 || end <= start || end > x.Cols() {
		return Tensor{}, autodiff.ErrDimension
	}
	if start == 0 && end == x.Cols() {
		return x, nil
	}
	if x.Rows() == 1 {
		return t.SliceFlat(ctx, x, start, 1, end-start)
	}
	if x.Rows()*x.Cols() >= math.MaxInt32 {
		return Tensor{}, autodiff.ErrDimension
	}
	m := make([]int32, x.Rows()*(end-start))
	k := 0
	for i := 0; i < x.Rows(); i++ {
		for j := start; j < end; j++ {
			m[k] = int32(i*x.Cols() + j)
			k++
		}
	}
	return t.Remap(ctx, x, x.Rows(), end-start, m)
}

// ConcatCols joins two matrices with the same sample count.
func (t *TapeOf[T]) ConcatCols(ctx context.Context, x, y Tensor) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	b, err := t.get(y)
	if err != nil {
		return Tensor{}, err
	}
	if a.rows != b.rows || a.cols > math.MaxInt-b.cols {
		return Tensor{}, autodiff.ErrDimension
	}
	r, err := t.allocate(ctx, a.rows, a.cols+b.cols, a.active || b.active, concatCols)
	if err != nil {
		return Tensor{}, err
	}
	for i := 0; i < a.rows; i++ {
		av, _ := a.value.Slice(i*a.cols, (i+1)*a.cols)
		bv, _ := b.value.Slice(i*b.cols, (i+1)*b.cols)
		d1, _ := r.value.Slice(i*r.cols, i*r.cols+a.cols)
		d2, _ := r.value.Slice(i*r.cols+a.cols, (i+1)*r.cols)
		if err = t.vo.CopyAsync(ctx, t.stream, d1, av); err != nil {
			return Tensor{}, t.fail(err)
		}
		if err = t.vo.CopyAsync(ctx, t.stream, d2, bv); err != nil {
			return Tensor{}, t.fail(err)
		}
	}
	return t.makeRecord(ctx, r, x, y)
}
func (t *TapeOf[T]) rowOp(ctx context.Context, x Tensor, kind tensor.RowKind, eps float64) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	if (kind == tensor.LayerNorm || kind == tensor.RMSNorm) && (!(T(eps) > 0) || !finiteCast[T](eps)) {
		return Tensor{}, autodiff.ErrDimension
	}
	cols := a.cols
	if kind == tensor.Max {
		cols = 1
	}
	r, err := t.allocate(ctx, a.rows, cols, a.active, rowReduce)
	if err != nil {
		return Tensor{}, err
	}
	r.rowKind, r.p = kind, eps
	if err = t.to.RowsAsync(ctx, t.stream, r.value, a.value, a.cols, kind, T(eps)); err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}

// NormalizeRows computes row-wise layer or RMS normalization without affine parameters.
func (t *TapeOf[T]) NormalizeRows(ctx context.Context, x Tensor, epsilon float64, rms bool) (Tensor, error) {
	kind := tensor.LayerNorm
	if rms {
		kind = tensor.RMSNorm
	}
	return t.rowOp(ctx, x, kind, epsilon)
}

// MaxRows returns each row's maximum. Its derivative selects the first tie.
func (t *TapeOf[T]) MaxRows(ctx context.Context, x Tensor) (Tensor, error) {
	return t.rowOp(ctx, x, tensor.Max, 0)
}

// SumCols reduces feature columns to one scalar per row.
func (t *TapeOf[T]) SumCols(ctx context.Context, x Tensor) (Tensor, error) {
	z, err := t.Transpose(ctx, x)
	if err != nil {
		return Tensor{}, err
	}
	z, err = t.SumRows(ctx, z)
	if err != nil {
		return Tensor{}, err
	}
	return t.Reshape(ctx, z, x.Rows(), 1)
}

// MeanCols returns one feature mean per row.
func (t *TapeOf[T]) MeanCols(ctx context.Context, x Tensor) (Tensor, error) {
	z, err := t.SumCols(ctx, x)
	if err != nil {
		return Tensor{}, err
	}
	return t.Scale(ctx, z, 1/float64(x.Cols()))
}

// BroadcastRow repeats a row across samples. Its adjoint sums the rows.
func (t *TapeOf[T]) BroadcastRow(ctx context.Context, x Tensor, rows int) (Tensor, error) {
	if err := t.Validate(ctx, x); err != nil {
		return Tensor{}, err
	}
	if x.Rows() != 1 || !shape(rows, x.Cols()) {
		return Tensor{}, autodiff.ErrDimension
	}
	if rows == 1 {
		return x, nil
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	r, err := t.allocate(ctx, rows, a.cols, a.active, broadcastRow)
	if err != nil {
		return Tensor{}, err
	}
	ones, err := t.oneVector(ctx, rows)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	if err = t.lo.GEMMAsync(ctx, t.stream, matrix(r.value, rows, a.cols), matrix(ones, rows, 1), matrix(a.value, 1, a.cols), 1, 0); err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}

// MulRow multiplies every sample by the same learnable feature row.
func (t *TapeOf[T]) MulRow(ctx context.Context, x, y Tensor) (Tensor, error) {
	if x.Cols() != y.Cols() {
		return Tensor{}, autodiff.ErrDimension
	}
	z, err := t.BroadcastRow(ctx, y, x.Rows())
	if err != nil {
		return Tensor{}, err
	}
	return t.Mul(ctx, x, z)
}

// Dropout applies an inverted Bernoulli mask only during training.
// The tape's explicit seed and operation counter determine the mask.
func (t *TapeOf[T]) Dropout(ctx context.Context, x Tensor, p float64, training bool) (Tensor, error) {
	if err := t.Validate(ctx, x); err != nil {
		return Tensor{}, err
	}
	if !(p >= 0 && T(p) < 1) {
		return Tensor{}, autodiff.ErrDimension
	}
	if !training || p == 0 {
		return x, nil
	}
	r, err := t.allocate(ctx, x.Rows(), x.Cols(), false, leaf)
	if err != nil {
		return Tensor{}, err
	}
	t.rng += 0x9e3779b97f4a7c15
	if err = t.to.DropoutMaskAsync(ctx, t.stream, r.value, T(p), t.rng); err != nil {
		return Tensor{}, t.fail(err)
	}
	m, err := t.makeRecord(ctx, r)
	if err != nil {
		return Tensor{}, err
	}
	return t.Mul(ctx, x, m)
}

// SetSeed sets the random stream for the current tape generation; call
// before recording any nodes. Equal seeds and shapes reproduce masks.
func (t *TapeOf[T]) SetSeed(ctx context.Context, seed uint64) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	if t.graph.Len() != 0 {
		return autodiff.ErrOperation
	}
	t.rng = seed
	return nil
}

func (t *TapeOf[T]) tensorBack(ctx context.Context, r, a, b *record[T]) error {
	s, g := t.stream, r.grad
	switch r.op {
	case reshape:
		if a.active {
			return t.vo.AXPYAsync(ctx, s, a.grad, g, 1)
		}
	case sliceFlat:
		if a.active {
			d, err := a.grad.Slice(r.start, r.start+g.Len())
			if err != nil {
				return err
			}
			return t.vo.AXPYAsync(ctx, s, d, g, 1)
		}
	case remap:
		if a.active {
			return t.to.MapAdjointAsync(ctx, s, a.grad, g, r.offsets, r.indices)
		}
	case concatCols:
		for i := 0; i < r.rows; i++ {
			if a.active {
				d, _ := a.grad.Slice(i*a.cols, (i+1)*a.cols)
				q, _ := g.Slice(i*r.cols, i*r.cols+a.cols)
				if err := t.vo.AXPYAsync(ctx, s, d, q, 1); err != nil {
					return err
				}
			}
			if b.active {
				d, _ := b.grad.Slice(i*b.cols, (i+1)*b.cols)
				q, _ := g.Slice(i*r.cols+a.cols, (i+1)*r.cols)
				if err := t.vo.AXPYAsync(ctx, s, d, q, 1); err != nil {
					return err
				}
			}
		}
	case rowReduce, logSoftmax:
		if !a.active {
			return nil
		}
		x, kind := a.value, r.rowKind
		if r.op == logSoftmax || kind == tensor.LogSoftmax {
			x, kind = r.value, tensor.LogSoftmax
		}
		temp, err := t.temp(ctx, a.value.Len(), 0)
		if err != nil {
			return err
		}
		if err = t.to.RowsBackwardAsync(ctx, s, temp, x, g, a.cols, kind, T(r.p)); err != nil {
			return err
		}
		return t.vo.AXPYAsync(ctx, s, a.grad, temp, 1)
	case broadcastRow:
		if a.active {
			ones, err := t.oneVector(ctx, r.rows)
			if err != nil {
				return err
			}
			return t.lo.GEMMAsync(ctx, s, matrix(a.grad, 1, a.cols), matrix(ones, 1, r.rows), matrix(g, r.rows, r.cols), 1, 1)
		}
	}
	return nil
}
