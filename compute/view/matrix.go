package view

import (
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
)

// Matrix is a typed rank-two strided view. The zero value is invalid.
type Matrix[T Scalar] struct{ denseView[T] }

// NewMatrix borrows a row-major matrix at storage element zero.
func NewMatrix[T Scalar](dev *compute.Device, data []T, rows, cols int) (Matrix[T], error) {
	d, err := NewDense(dev, data, descriptor.Shape{rows, cols})
	if err != nil {
		return Matrix[T]{}, err
	}
	return d.AsMatrix()
}

// NewStridedMatrix borrows a matrix with arbitrary signed element strides.
func NewStridedMatrix[T Scalar](dev *compute.Device, data []T, offset, rows, cols, rowStride, colStride int) (Matrix[T], error) {
	d, err := NewStrided(dev, data, offset, descriptor.Shape{rows, cols}, []int{rowStride, colStride})
	if err != nil {
		return Matrix[T]{}, err
	}
	return d.AsMatrix()
}

// Rows returns the logical row count.
func (m Matrix[T]) Rows() int {
	if !m.Valid() {
		return 0
	}
	return m.desc.Shape[0]
}

// Cols returns the logical column count.
func (m Matrix[T]) Cols() int {
	if !m.Valid() {
		return 0
	}
	return m.desc.Shape[1]
}

// RowStride returns the element displacement between successive rows.
func (m Matrix[T]) RowStride() int {
	if !m.Valid() {
		return 0
	}
	return m.desc.Strides[0]
}

// ColStride returns the element displacement between successive columns.
func (m Matrix[T]) ColStride() int {
	if !m.Valid() {
		return 0
	}
	return m.desc.Strides[1]
}

func (m Matrix[T]) index(row, col int) int {
	if row < 0 || row >= m.Rows() || col < 0 || col >= m.Cols() {
		panic(ErrIndex)
	}
	return m.offset + row*m.RowStride() + col*m.ColStride()
}

// At returns a host element; device-backed views panic with ErrHostAccess.
// An invalid index panics with ErrIndex.
func (m Matrix[T]) At(row, col int) T { return m.hostData()[m.index(row, col)] }

// Set writes a host element; device-backed views panic with ErrHostAccess.
// An invalid index panics with ErrIndex.
func (m Matrix[T]) Set(row, col int, value T) { m.hostData()[m.index(row, col)] = value }

// Transpose returns a non-copying transposed view. An invalid input produces
// an invalid view.
func (m Matrix[T]) Transpose() Matrix[T] {
	if !m.Valid() {
		return Matrix[T]{}
	}
	h := m.denseView
	h.desc = m.desc.Clone()
	h.desc.Shape[0], h.desc.Shape[1] = h.desc.Shape[1], h.desc.Shape[0]
	h.desc.Strides[0], h.desc.Strides[1] = h.desc.Strides[1], h.desc.Strides[0]
	return Matrix[T]{h}
}

// Submatrix selects half-open logical row and column intervals.
func (m Matrix[T]) Submatrix(rowStart, rowEnd, colStart, colEnd int) (Matrix[T], error) {
	d, err := m.Dense().Slice(0, rowStart, rowEnd, 1)
	if err != nil {
		return Matrix[T]{}, err
	}
	d, err = d.Slice(1, colStart, colEnd, 1)
	if err != nil {
		return Matrix[T]{}, err
	}
	return d.AsMatrix()
}

// Row returns a borrowed row vector.
func (m Matrix[T]) Row(row int) (Vector[T], error) {
	if !m.Valid() {
		return Vector[T]{}, ErrInvalidView
	}
	if row < 0 || row >= m.Rows() {
		return Vector[T]{}, ErrIndex
	}
	off := m.offset
	if m.Cols() > 0 {
		off += row * m.RowStride()
	}
	d, err := descriptor.NewStrided(m.desc.DType, descriptor.Shape{m.Cols()}, []int{m.ColStride()})
	if err != nil {
		return Vector[T]{}, err
	}
	h, err := m.rebind(off, d)
	return Vector[T]{h}, err
}

// Col returns a borrowed column vector.
func (m Matrix[T]) Col(col int) (Vector[T], error) {
	if !m.Valid() {
		return Vector[T]{}, ErrInvalidView
	}
	if col < 0 || col >= m.Cols() {
		return Vector[T]{}, ErrIndex
	}
	off := m.offset
	if m.Rows() > 0 {
		off += col * m.ColStride()
	}
	d, err := descriptor.NewStrided(m.desc.DType, descriptor.Shape{m.Rows()}, []int{m.RowStride()})
	if err != nil {
		return Vector[T]{}, err
	}
	h, err := m.rebind(off, d)
	return Vector[T]{h}, err
}
