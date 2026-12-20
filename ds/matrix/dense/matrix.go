// Package dense provides owning, contiguous row-major matrix storage.
package dense

import (
	"errors"
	"math"
	"slices"
)

var ErrDimension = errors.New("dense: invalid matrix dimensions")

// Matrix owns a row-major allocation. A copied Matrix value shares its data;
// Clone creates independent storage. The zero value is invalid. Data and Row
// borrow writable storage, which must not be modified concurrently.
type Matrix[T any] struct {
	rows, cols int
	data       []T
}

// New copies exactly rows*cols values into an owning matrix.
func New[T any](rows, cols int, values []T) (Matrix[T], error) {
	if rows <= 0 || cols <= 0 || rows > math.MaxInt/cols || len(values) != rows*cols {
		return Matrix[T]{}, ErrDimension
	}
	return Matrix[T]{rows, cols, slices.Clone(values)}, nil
}

// Zeros allocates a matrix filled with the element type's zero value.
func Zeros[T any](rows, cols int) (Matrix[T], error) {
	if rows <= 0 || cols <= 0 || rows > math.MaxInt/cols {
		return Matrix[T]{}, ErrDimension
	}
	return Matrix[T]{rows, cols, make([]T, rows*cols)}, nil
}

func (m Matrix[T]) Rows() int { return m.rows }
func (m Matrix[T]) Cols() int { return m.cols }

// Valid reports whether m was constructed with positive dimensions.
func (m Matrix[T]) Valid() bool {
	return m.rows > 0 && m.cols > 0 && m.rows <= math.MaxInt/m.cols && len(m.data) == m.rows*m.cols
}

// Data borrows the entire contiguous row-major storage.
func (m Matrix[T]) Data() []T { return m.data }

// Row borrows one row. An invalid index panics.
func (m Matrix[T]) Row(i int) []T {
	if i < 0 || i >= m.rows {
		panic("dense: row index out of bounds")
	}
	start := i * m.cols
	return m.data[start : start+m.cols : start+m.cols]
}

// At and Set panic on out-of-range indices.
func (m Matrix[T]) At(i, j int) T     { return m.Row(i)[j] }
func (m Matrix[T]) Set(i, j int, v T) { m.Row(i)[j] = v }

// Clone returns independent storage (or a zero matrix for an invalid matrix).
func (m Matrix[T]) Clone() Matrix[T] {
	if !m.Valid() {
		return Matrix[T]{}
	}
	return Matrix[T]{m.rows, m.cols, slices.Clone(m.data)}
}
