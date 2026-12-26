package csr

import "go-toolkit/ds/matrix/dense"

// FromDense creates canonical CSR, omitting entries equal to the zero value.
func FromDense[T comparable](x dense.Matrix[T]) (*Matrix[T], error) {
	if !x.Valid() {
		return nil, ErrInvalid
	}
	var zero T
	offsets := make([]int, x.Rows()+1)
	var indices []int
	var values []T
	for i := 0; i < x.Rows(); i++ {
		for j, v := range x.Row(i) {
			if v != zero {
				indices = append(indices, j)
				values = append(values, v)
			}
		}
		offsets[i+1] = len(values)
	}
	return New(x.Rows(), x.Cols(), offsets, indices, values)
}

// Dense materializes implicit zeros in a new contiguous matrix.
func (m *Matrix[T]) Dense() (dense.Matrix[T], error) {
	if m == nil {
		return dense.Matrix[T]{}, ErrInvalid
	}
	x, err := dense.Zeros[T](m.rows, m.cols)
	if err != nil {
		return x, err
	}
	for i := 0; i < m.rows; i++ {
		a, b := m.RowRange(i)
		for k := a; k < b; k++ {
			x.Set(i, m.Column(k), m.Value(k))
		}
	}
	return x, nil
}
