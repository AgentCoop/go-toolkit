package preprocessing

import (
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
)

// MeanImputer replaces NaN feature values with fitted column means.
// Infinities and columns with no observed values are rejected during fitting.
type MeanImputer struct{ means []float64 }

func FitMeanImputer(x dense.Matrix[float64]) (*MeanImputer, error) {
	if !x.Valid() {
		return nil, learning.ErrDimension
	}
	counts := make([]int, x.Cols())
	for i := 0; i < x.Rows(); i++ {
		for j, v := range x.Row(i) {
			if math.IsInf(v, 0) {
				return nil, learning.ErrNonFinite
			}
			if !math.IsNaN(v) {
				counts[j]++
			}
		}
	}
	for _, n := range counts {
		if n == 0 {
			return nil, learning.ErrNonFinite
		}
	}
	m, c := make([]float64, x.Cols()), make([]float64, x.Cols())
	for i := 0; i < x.Rows(); i++ {
		for j, v := range x.Row(i) {
			if !math.IsNaN(v) {
				y := v/float64(counts[j]) - c[j]
				t := m[j] + y
				c[j] = (t - m[j]) - y
				m[j] = t
			}
		}
	}
	if err := check.Values(m); err != nil {
		return nil, err
	}
	return &MeanImputer{m}, nil
}
func (i *MeanImputer) Means() []float64 {
	if i == nil {
		return nil
	}
	return slices.Clone(i.means)
}
func (i *MeanImputer) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if i == nil || len(i.means) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if !x.Valid() || x.Cols() != len(i.means) {
		return dense.Matrix[float64]{}, learning.ErrDimension
	}
	out := x.Clone()
	for r := 0; r < x.Rows(); r++ {
		for c, v := range x.Row(r) {
			if math.IsInf(v, 0) {
				return dense.Matrix[float64]{}, learning.ErrNonFinite
			}
			if math.IsNaN(v) {
				out.Set(r, c, i.means[c])
			}
		}
	}
	return out, nil
}
