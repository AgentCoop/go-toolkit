// Package rowset provides internal dense/CSR row access without materializing
// implicit zeros. Dense storage is borrowed only for the duration of a call.
package rowset

import (
	"context"
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
	"go-toolkit/ds/matrix/sparse/csr"
)

type Rows struct {
	d dense.Matrix[float64]
	s *csr.Matrix[float64]
}

func Dense(x dense.Matrix[float64]) Rows { return Rows{d: x} }
func Sparse(x *csr.Matrix[float64]) Rows { return Rows{s: x} }
func (r Rows) Rows() int {
	if r.s != nil {
		return r.s.Rows()
	}
	return r.d.Rows()
}
func (r Rows) Cols() int {
	if r.s != nil {
		return r.s.Cols()
	}
	return r.d.Cols()
}
func (r Rows) Validate(ctx context.Context, features int) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if r.Rows() < 1 || r.Cols() < 1 || r.Cols() != features || r.s == nil && !r.d.Valid() {
		return learning.ErrDimension
	}
	if r.s == nil {
		return check.Values(r.d.Data())
	}
	for i := 0; i < r.s.NNZ(); i++ {
		if i%4096 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if !check.Finite(r.s.Value(i)) {
			return learning.ErrNonFinite
		}
	}
	return nil
}

// Each visits explicitly nonzero values in increasing column order.
func (r Rows) Each(i int, f func(int, float64)) {
	if r.s == nil {
		for j, v := range r.d.Row(i) {
			if v != 0 {
				f(j, v)
			}
		}
		return
	}
	a, b := r.s.RowRange(i)
	for k := a; k < b; k++ {
		if v := r.s.Value(k); v != 0 {
			f(r.s.Column(k), v)
		}
	}
}

// All visits every coordinate, including implicit zero values.
func (r Rows) All(i int, f func(int, float64)) {
	if r.s == nil {
		for j, v := range r.d.Row(i) {
			f(j, v)
		}
		return
	}
	a, b := r.s.RowRange(i)
	for j := 0; j < r.s.Cols(); j++ {
		if a < b && r.s.Column(a) == j {
			f(j, r.s.Value(a))
			a++
		} else {
			f(j, 0)
		}
	}
}
func (r Rows) Dot(i int, w []float64, scale, bias float64) float64 {
	v := bias
	r.Each(i, func(j int, a float64) { v = math.FMA(a, w[j]*scale, v) })
	return v
}
func (r Rows) Norm(i int) float64 {
	v := 0.
	r.Each(i, func(_ int, a float64) { v = math.Hypot(v, a) })
	return v
}
