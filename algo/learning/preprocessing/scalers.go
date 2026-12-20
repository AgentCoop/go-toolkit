// Package preprocessing provides fitted, reusable host data transformations.
// Fit on training data only and reuse the resulting transformation elsewhere.
package preprocessing

import (
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
)

// StandardScaler stores feature means and population standard deviations.
// Constant columns have a scale of one and are mapped to zero on training data.
type StandardScaler struct{ mean, scale []float64 }

func FitStandardScaler(x dense.Matrix[float64]) (*StandardScaler, error) {
	mean, err := check.ColumnMeans(x)
	if err != nil {
		return nil, err
	}
	scale := make([]float64, x.Cols())
	rootN := math.Sqrt(float64(x.Rows()))
	for i := 0; i < x.Rows(); i++ {
		for j, v := range x.Row(i) {
			scale[j] = math.Hypot(scale[j], (v-mean[j])/rootN)
		}
	}
	for j, s := range scale {
		if s == 0 {
			scale[j] = 1
		}
	}
	if err := check.Values(scale); err != nil {
		return nil, err
	}
	return &StandardScaler{mean, scale}, nil
}

func (s *StandardScaler) Mean() []float64 {
	if s == nil {
		return nil
	}
	return slices.Clone(s.mean)
}
func (s *StandardScaler) Scale() []float64 {
	if s == nil {
		return nil
	}
	return slices.Clone(s.scale)
}
func (s *StandardScaler) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if s == nil || len(s.mean) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return transform(x, s.mean, s.scale, false)
}
func (s *StandardScaler) InverseTransform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if s == nil || len(s.mean) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return transform(x, s.mean, s.scale, true)
}

// MinMaxScaler maps each feature's fitted minimum and maximum to zero and
// one, respectively. Constant features use unit scale. Values outside
// the training range are not clipped.
type MinMaxScaler struct{ minimum, span []float64 }

func FitMinMaxScaler(x dense.Matrix[float64]) (*MinMaxScaler, error) {
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	lo, hi := slices.Clone(x.Row(0)), slices.Clone(x.Row(0))
	for i := 1; i < x.Rows(); i++ {
		for j, v := range x.Row(i) {
			lo[j] = min(lo[j], v)
			hi[j] = max(hi[j], v)
		}
	}
	span := make([]float64, x.Cols())
	for j := range span {
		span[j] = hi[j] - lo[j]
		if span[j] == 0 {
			span[j] = 1
		}
	}
	if err := check.Values(span); err != nil {
		return nil, err
	}
	return &MinMaxScaler{lo, span}, nil
}
func (s *MinMaxScaler) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if s == nil || len(s.minimum) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return transform(x, s.minimum, s.span, false)
}
func (s *MinMaxScaler) InverseTransform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if s == nil || len(s.minimum) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return transform(x, s.minimum, s.span, true)
}

func transform(x dense.Matrix[float64], offset, scale []float64, inverse bool) (dense.Matrix[float64], error) {
	if err := check.Matrix(x); err != nil {
		return dense.Matrix[float64]{}, err
	}
	if x.Cols() != len(offset) {
		return dense.Matrix[float64]{}, learning.ErrDimension
	}
	out := x.Clone()
	for i := 0; i < x.Rows(); i++ {
		for j, v := range x.Row(i) {
			if inverse {
				out.Set(i, j, v*scale[j]+offset[j])
			} else {
				out.Set(i, j, (v-offset[j])/scale[j])
			}
		}
	}
	if err := check.Values(out.Data()); err != nil {
		return dense.Matrix[float64]{}, err
	}
	return out, nil
}

// L2NormalizeRows returns a detached matrix with each nonzero row scaled
// to unit Euclidean norm. Zero rows remain zero.
func L2NormalizeRows(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if err := check.Matrix(x); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out := x.Clone()
	for i := 0; i < x.Rows(); i++ {
		var scale, norm float64
		for _, v := range x.Row(i) {
			scale = max(scale, math.Abs(v))
		}
		if scale == 0 {
			continue
		}
		for _, v := range x.Row(i) {
			norm = math.Hypot(norm, v/scale)
		}
		for j, v := range x.Row(i) {
			out.Set(i, j, (v/scale)/norm)
		}
	}
	return out, nil
}
