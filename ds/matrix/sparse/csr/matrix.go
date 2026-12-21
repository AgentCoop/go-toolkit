// Package csr provides immutable canonical compressed sparse row matrices.
package csr

import (
	"errors"
	"go-toolkit/ds/matrix/sparse/csc"
	"math"
	"slices"
)

var ErrInvalid = errors.New("csr: invalid matrix storage")

// Matrix owns a canonical CSR structure and its numerical values. A copy of
// the pointer may be shared across readers. Columns in each row are strictly
// increasing. There is no implicit removal of structurally present zeros.
type Matrix[T any] struct {
	rows, cols       int
	offsets, indices []int
	values           []T
}

// New copies and validates canonical CSR arrays.
func New[T any](rows, cols int, offsets, indices []int, values []T) (*Matrix[T], error) {
	if rows < 0 || cols < 0 || rows == math.MaxInt || len(offsets) != rows+1 || len(indices) != len(values) || offsets[0] != 0 || offsets[rows] != len(values) {
		return nil, ErrInvalid
	}
	for i := 0; i < rows; i++ {
		begin, end := offsets[i], offsets[i+1]
		if begin < 0 || end < begin || end > len(indices) {
			return nil, ErrInvalid
		}
		prev := -1
		for k := begin; k < end; k++ {
			j := indices[k]
			if j <= prev || j >= cols {
				return nil, ErrInvalid
			}
			prev = j
		}
	}
	return &Matrix[T]{rows, cols, slices.Clone(offsets), slices.Clone(indices), slices.Clone(values)}, nil
}

// FromCSC converts the original canonical CSC slot order to CSR in O(rows +
// cols + nnz) work, without dense storage or sorting.
func FromCSC[T any](p *csc.Pattern, values []T) (*Matrix[T], error) {
	if p == nil || p.Rows() == math.MaxInt || len(values) != p.NNZ() {
		return nil, ErrInvalid
	}
	rp := make([]int, p.Rows()+1)
	cp, ri := p.ColumnPointers(), p.RowIndices()
	for _, i := range ri {
		rp[i+1]++
	}
	for i := 1; i < len(rp); i++ {
		rp[i] += rp[i-1]
	}
	next := slices.Clone(rp)
	ci := make([]int, len(values))
	v := make([]T, len(values))
	for j := 0; j < p.Cols(); j++ {
		for k := cp[j]; k < cp[j+1]; k++ {
			i := ri[k]
			q := next[i]
			next[i]++
			ci[q] = j
			v[q] = values[k]
		}
	}
	return &Matrix[T]{p.Rows(), p.Cols(), rp, ci, v}, nil
}

func (m *Matrix[T]) Rows() int { return m.rows }
func (m *Matrix[T]) Cols() int { return m.cols }
func (m *Matrix[T]) NNZ() int  { return len(m.values) }

// RowRange returns a half-open range of slots. An invalid row panics.
func (m *Matrix[T]) RowRange(i int) (int, int) { return m.offsets[i], m.offsets[i+1] }
func (m *Matrix[T]) Column(k int) int          { return m.indices[k] }
func (m *Matrix[T]) Value(k int) T             { return m.values[k] }

// Arrays returns detached copies, suitable for building numerical factors.
func (m *Matrix[T]) Arrays() ([]int, []int, []T) {
	return slices.Clone(m.offsets), slices.Clone(m.indices), slices.Clone(m.values)
}

// Slot returns the offset of a structural entry.
func (m *Matrix[T]) Slot(i, j int) (int, bool) {
	if m == nil || i < 0 || i >= m.rows || j < 0 || j >= m.cols {
		return -1, false
	}
	begin, end := m.RowRange(i)
	k, ok := slices.BinarySearch(m.indices[begin:end], j)
	if !ok {
		return -1, false
	}
	return begin + k, true
}
