// Package check shares validation across learning algorithms.
package check

import (
	"context"
	"fmt"
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/ds/matrix/dense"
)

func Context(ctx context.Context) error {
	if ctx == nil {
		return learning.ErrInvalidContext
	}
	return ctx.Err()
}
func Finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }
func Values(x []float64) error {
	for i, v := range x {
		if !Finite(v) {
			return fmt.Errorf("%w at index %d", learning.ErrNonFinite, i)
		}
	}
	return nil
}
func Pair(a, b []float64) error {
	if len(a) == 0 || len(a) != len(b) {
		return learning.ErrDimension
	}
	if err := Values(a); err != nil {
		return err
	}
	return Values(b)
}
func Matrix(x dense.Matrix[float64]) error {
	if !x.Valid() {
		return learning.ErrDimension
	}
	return Values(x.Data())
}
func Supervised(x dense.Matrix[float64], y []float64) error {
	if err := Matrix(x); err != nil {
		return err
	}
	if len(y) != x.Rows() {
		return learning.ErrDimension
	}
	return Values(y)
}

// Mean computes the mean as a sum of scaled terms to avoid overflow in the
// unscaled sum. It rejects a nonfinite result.
func Mean(x []float64) (float64, error) {
	if len(x) == 0 {
		return 0, learning.ErrDimension
	}
	if err := Values(x); err != nil {
		return 0, err
	}
	constant := true
	for _, v := range x[1:] {
		if v != x[0] {
			constant = false
			break
		}
	}
	if constant {
		return x[0], nil
	}
	var s, c float64
	n := float64(len(x))
	for _, v := range x {
		y := v/n - c
		t := s + y
		c = (t - s) - y
		s = t
	}
	if !Finite(s) {
		return 0, learning.ErrNonFinite
	}
	return s, nil
}

// ColumnMeans returns the finite feature means of a finite matrix.
func ColumnMeans(x dense.Matrix[float64]) ([]float64, error) {
	if err := Matrix(x); err != nil {
		return nil, err
	}
	s, c := make([]float64, x.Cols()), make([]float64, x.Cols())
	constant := make([]bool, x.Cols())
	for j := range constant {
		constant[j] = true
	}
	n := float64(x.Rows())
	for i := 0; i < x.Rows(); i++ {
		for j, v := range x.Row(i) {
			if v != x.At(0, j) {
				constant[j] = false
			}
			y := v/n - c[j]
			t := s[j] + y
			c[j] = (t - s[j]) - y
			s[j] = t
		}
	}
	for j, same := range constant {
		if same {
			s[j] = x.At(0, j)
		}
	}
	if err := Values(s); err != nil {
		return nil, err
	}
	return s, nil
}

// Center returns a new row-major matrix with feature means subtracted.
func Center(x dense.Matrix[float64], means []float64) (dense.Matrix[float64], error) {
	if !x.Valid() || len(means) != x.Cols() {
		return dense.Matrix[float64]{}, learning.ErrDimension
	}
	out := x.Clone()
	for i := 0; i < x.Rows(); i++ {
		for j, v := range x.Row(i) {
			out.Set(i, j, v-means[j])
		}
	}
	if err := Values(out.Data()); err != nil {
		return dense.Matrix[float64]{}, err
	}
	return out, nil
}
