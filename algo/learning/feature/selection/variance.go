// Package selection implements fitted feature selection.
package selection

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
)

// VarianceThreshold keeps features with population variance above threshold.
type VarianceThreshold struct {
	features  int
	indices   []int
	variances []float64
}

func FitVarianceThreshold(x dense.Matrix[float64], threshold float64) (*VarianceThreshold, error) {
	if !check.Finite(threshold) || threshold < 0 {
		return nil, learning.ErrInvalidOption
	}
	means, err := check.ColumnMeans(x)
	if err != nil {
		return nil, err
	}
	v := make([]float64, x.Cols())
	n := math.Sqrt(float64(x.Rows()))
	for i := 0; i < x.Rows(); i++ {
		for j, xj := range x.Row(i) {
			v[j] = math.Hypot(v[j], (xj-means[j])/n)
		}
	}
	idx := []int{}
	for j, s := range v {
		v[j] = s * s
		if v[j] > threshold {
			idx = append(idx, j)
		}
	}
	if err := check.Values(v); err != nil {
		return nil, err
	}
	if len(idx) == 0 {
		return nil, learning.ErrDimension
	}
	return &VarianceThreshold{x.Cols(), idx, v}, nil
}
func (m *VarianceThreshold) Indices() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.indices)
}
func (m *VarianceThreshold) Variances() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.variances)
}
func (m *VarianceThreshold) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || len(m.indices) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.indices))
	if err != nil {
		return out, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		for j, k := range m.indices {
			out.Set(i, j, x.At(i, k))
		}
	}
	return out, nil
}
