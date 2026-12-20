package accelerated

import (
	"context"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/compute/descriptor"
	"math"
	"slices"
)

// Array associates a differentiable tensor with arbitrary-rank C-order dimensions.
// It owns no numerical storage. The tape owns the underlying tensor.
// Rank zero represents one scalar. Empty extents are not supported.
type Array struct {
	value Tensor
	dims  descriptor.Shape
}

func (a Array) Shape() descriptor.Shape { return a.dims.Clone() }
func (a Array) Tensor() Tensor          { return a.value }
func (a Array) Rank() int               { return len(a.dims) }
func count(d descriptor.Shape) (int, error) {
	n, err := d.NumElements()
	if err != nil || n < 1 || n >= math.MaxInt32 {
		return 0, autodiff.ErrDimension
	}
	return n, nil
}

// AsArray associates logical dimensions with an existing contiguous tensor.
func (t *TapeOf[T]) AsArray(ctx context.Context, x Tensor, dims ...int) (Array, error) {
	if err := t.Validate(ctx, x); err != nil {
		return Array{}, err
	}
	d := descriptor.Shape(dims)
	n, err := count(d)
	if err != nil || n != x.Rows()*x.Cols() {
		return Array{}, autodiff.ErrDimension
	}
	return Array{x, d.Clone()}, nil
}
func (t *TapeOf[T]) InputND(ctx context.Context, dims descriptor.Shape, data []T, active bool) (Array, error) {
	n, err := count(dims)
	if err != nil {
		return Array{}, err
	}
	x, err := t.Input(ctx, 1, n, data, active)
	if err != nil {
		return Array{}, err
	}
	return Array{x, dims.Clone()}, nil
}
func (t *TapeOf[T]) ReshapeND(ctx context.Context, a Array, dims ...int) (Array, error) {
	return t.AsArray(ctx, a.value, dims...)
}

// Matrix materializes rank-two shape metadata without a numerical copy.
func (t *TapeOf[T]) Matrix(ctx context.Context, a Array, rows, cols int) (Tensor, error) {
	return t.Reshape(ctx, a.value, rows, cols)
}
func (t *TapeOf[T]) PermuteND(ctx context.Context, a Array, axes ...int) (Array, error) {
	if err := t.Validate(ctx, a.value); err != nil {
		return Array{}, err
	}
	if len(axes) != len(a.dims) {
		return Array{}, autodiff.ErrDimension
	}
	d := make(descriptor.Shape, len(axes))
	seen := make([]bool, len(axes))
	strides, _ := a.dims.ContiguousStrides()
	for i, axis := range axes {
		if axis < 0 || axis >= len(axes) || seen[axis] {
			return Array{}, autodiff.ErrDimension
		}
		seen[axis] = true
		d[i] = a.dims[axis]
	}
	n, err := count(d)
	if err != nil {
		return Array{}, err
	}
	m := make([]int32, n)
	for k := range m {
		q, j := k, 0
		for i := len(d) - 1; i >= 0; i-- {
			j += (q % d[i]) * strides[axes[i]]
			q /= d[i]
		}
		m[k] = int32(j)
	}
	z, err := t.Remap(ctx, a.value, 1, n, m)
	if err != nil {
		return Array{}, err
	}
	return Array{z, d}, nil
}

// BroadcastND materializes NumPy-style trailing-axis broadcasting.
func (t *TapeOf[T]) BroadcastND(ctx context.Context, a Array, dims ...int) (Array, error) {
	if err := t.Validate(ctx, a.value); err != nil {
		return Array{}, err
	}
	d := descriptor.Shape(dims)
	n, err := count(d)
	if err != nil || len(d) < len(a.dims) {
		return Array{}, autodiff.ErrDimension
	}
	shift := len(d) - len(a.dims)
	strides, _ := a.dims.ContiguousStrides()
	for i, v := range a.dims {
		if v != 1 && v != d[i+shift] {
			return Array{}, autodiff.ErrDimension
		}
	}
	if slices.Equal(a.dims, d) {
		return a, nil
	}
	m := make([]int32, n)
	for k := range m {
		q, j := k, 0
		for i := len(d) - 1; i >= 0; i-- {
			v := q % d[i]
			q /= d[i]
			if i >= shift && a.dims[i-shift] != 1 {
				j += v * strides[i-shift]
			}
		}
		m[k] = int32(j)
	}
	z, err := t.Remap(ctx, a.value, 1, n, m)
	if err != nil {
		return Array{}, err
	}
	return Array{z, d.Clone()}, nil
}

// BinaryND broadcasts both operands to the common shape before the operation.
func (t *TapeOf[T]) binaryND(ctx context.Context, a, b Array, fn func(context.Context, Tensor, Tensor) (Tensor, error)) (Array, error) {
	if err := t.Validate(ctx, a.value); err != nil {
		return Array{}, err
	}
	if err := t.Validate(ctx, b.value); err != nil {
		return Array{}, err
	}
	d := make(descriptor.Shape, max(len(a.dims), len(b.dims)))
	for i := range d {
		u, v := 1, 1
		if j := i - len(d) + len(a.dims); j >= 0 {
			u = a.dims[j]
		}
		if j := i - len(d) + len(b.dims); j >= 0 {
			v = b.dims[j]
		}
		if u != 1 && v != 1 && u != v {
			return Array{}, autodiff.ErrDimension
		}
		d[i] = max(u, v)
	}
	aa, err := t.BroadcastND(ctx, a, d...)
	if err != nil {
		return Array{}, err
	}
	bb, err := t.BroadcastND(ctx, b, d...)
	if err != nil {
		return Array{}, err
	}
	n, err := count(d)
	if err != nil {
		return Array{}, err
	}
	x, err := t.Reshape(ctx, aa.value, 1, n)
	if err != nil {
		return Array{}, err
	}
	y, err := t.Reshape(ctx, bb.value, 1, n)
	if err != nil {
		return Array{}, err
	}
	z, err := fn(ctx, x, y)
	if err != nil {
		return Array{}, err
	}
	return Array{z, d}, nil
}
func (t *TapeOf[T]) AddND(ctx context.Context, a, b Array) (Array, error) {
	return t.binaryND(ctx, a, b, t.Add)
}
func (t *TapeOf[T]) SubND(ctx context.Context, a, b Array) (Array, error) {
	return t.binaryND(ctx, a, b, t.Sub)
}
func (t *TapeOf[T]) MulND(ctx context.Context, a, b Array) (Array, error) {
	return t.binaryND(ctx, a, b, t.Mul)
}
func (t *TapeOf[T]) DivND(ctx context.Context, a, b Array) (Array, error) {
	return t.binaryND(ctx, a, b, t.Div)
}

// SumAxisND sums one axis; keep retains that axis with extent one.
func (t *TapeOf[T]) SumAxisND(ctx context.Context, a Array, axis int, keep bool) (Array, error) {
	if err := t.Validate(ctx, a.value); err != nil {
		return Array{}, err
	}
	if axis < 0 || axis >= len(a.dims) {
		return Array{}, autodiff.ErrDimension
	}
	axes := make([]int, 0, len(a.dims))
	for i := range a.dims {
		if i != axis {
			axes = append(axes, i)
		}
	}
	axes = append(axes, axis)
	p, err := t.PermuteND(ctx, a, axes...)
	if err != nil {
		return Array{}, err
	}
	n, _ := count(a.dims)
	z, err := t.Reshape(ctx, p.value, n/a.dims[axis], a.dims[axis])
	if err != nil {
		return Array{}, err
	}
	z, err = t.SumCols(ctx, z)
	if err != nil {
		return Array{}, err
	}
	d := a.dims.Clone()
	if keep {
		d[axis] = 1
	} else {
		d = slices.Delete(d, axis, axis+1)
	}
	return Array{z, d}, nil
}
func (t *TapeOf[T]) MeanAxisND(ctx context.Context, a Array, axis int, keep bool) (Array, error) {
	z, err := t.SumAxisND(ctx, a, axis, keep)
	if err != nil {
		return Array{}, err
	}
	z.value, err = t.Scale(ctx, z.value, 1/float64(a.dims[axis]))
	return z, err
}
