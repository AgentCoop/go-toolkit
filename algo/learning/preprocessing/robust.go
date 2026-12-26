package preprocessing

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
	"sort"
)

// quantile uses linear interpolation between sorted observations.
func quantile(sorted []float64, q float64) float64 {
	p := q * float64(len(sorted)-1)
	i := int(p)
	f := p - float64(i)
	if i == len(sorted)-1 {
		return sorted[i]
	}
	return (1-f)*sorted[i] + f*sorted[i+1]
}

// RobustScaler uses the median and interquartile range. Constant scales use one.
type RobustScaler struct{ center, scale []float64 }

func FitRobustScaler(x dense.Matrix[float64]) (*RobustScaler, error) {
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	c, s := make([]float64, x.Cols()), make([]float64, x.Cols())
	col := make([]float64, x.Rows())
	for j := range c {
		for i := range col {
			col[i] = x.At(i, j)
		}
		sort.Float64s(col)
		c[j] = quantile(col, .5)
		s[j] = quantile(col, .75) - quantile(col, .25)
		if s[j] == 0 {
			s[j] = 1
		}
	}
	if err := check.Values(s); err != nil {
		return nil, err
	}
	return &RobustScaler{c, s}, nil
}
func (s *RobustScaler) Center() []float64 {
	if s == nil {
		return nil
	}
	return slices.Clone(s.center)
}
func (s *RobustScaler) Scale() []float64 {
	if s == nil {
		return nil
	}
	return slices.Clone(s.scale)
}
func (s *RobustScaler) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if s == nil || len(s.center) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return transform(x, s.center, s.scale, false)
}
func (s *RobustScaler) InverseTransform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if s == nil || len(s.center) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return transform(x, s.center, s.scale, true)
}

// MaxAbsScaler divides each column by its largest absolute training value.
type MaxAbsScaler struct{ scale []float64 }

func FitMaxAbsScaler(x dense.Matrix[float64]) (*MaxAbsScaler, error) {
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	s := make([]float64, x.Cols())
	for i := 0; i < x.Rows(); i++ {
		for j, v := range x.Row(i) {
			s[j] = max(s[j], math.Abs(v))
		}
	}
	for j, v := range s {
		if v == 0 {
			s[j] = 1
		}
	}
	return &MaxAbsScaler{s}, nil
}
func (s *MaxAbsScaler) Scale() []float64 {
	if s == nil {
		return nil
	}
	return slices.Clone(s.scale)
}
func (s *MaxAbsScaler) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if s == nil || len(s.scale) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return transform(x, make([]float64, len(s.scale)), s.scale, false)
}
func (s *MaxAbsScaler) InverseTransform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if s == nil || len(s.scale) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return transform(x, make([]float64, len(s.scale)), s.scale, true)
}

// MedianImputer substitutes fitted medians for NaN; infinite values and
// entirely missing training columns are rejected.
type MedianImputer struct{ medians []float64 }

func FitMedianImputer(x dense.Matrix[float64]) (*MedianImputer, error) {
	if !x.Valid() {
		return nil, learning.ErrDimension
	}
	m := make([]float64, x.Cols())
	col := make([]float64, 0, x.Rows())
	for j := range m {
		col = col[:0]
		for i := 0; i < x.Rows(); i++ {
			v := x.At(i, j)
			if math.IsInf(v, 0) {
				return nil, learning.ErrNonFinite
			}
			if !math.IsNaN(v) {
				col = append(col, v)
			}
		}
		if len(col) == 0 {
			return nil, learning.ErrNonFinite
		}
		sort.Float64s(col)
		m[j] = quantile(col, .5)
	}
	return &MedianImputer{m}, nil
}
func (s *MedianImputer) Medians() []float64 {
	if s == nil {
		return nil
	}
	return slices.Clone(s.medians)
}
func (s *MedianImputer) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if s == nil {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return (&MeanImputer{s.medians}).Transform(x)
}

// QuantileTransformer maps observed ranks to [0,1] with interpolation
// between distinct values. Ties use their average rank. Extrapolation clips.
// A constant training column always maps to 0.5. Storage is O(rows*cols).
type QuantileTransformer struct{ columns [][]float64 }

func FitQuantileTransformer(x dense.Matrix[float64]) (*QuantileTransformer, error) {
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	cols := make([][]float64, x.Cols())
	for j := range cols {
		col := make([]float64, x.Rows())
		for i := range col {
			col[i] = x.At(i, j)
		}
		sort.Float64s(col)
		cols[j] = col
	}
	return &QuantileTransformer{cols}, nil
}
func rankAt(col []float64, i int) float64 {
	v := col[i]
	lo := sort.SearchFloat64s(col, v)
	hi := sort.Search(len(col), func(j int) bool { return col[j] > v })
	return (float64(lo) + float64(hi-1)) / (2 * float64(len(col)-1))
}
func (s *QuantileTransformer) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if s == nil || len(s.columns) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, len(s.columns)); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out := x.Clone()
	for i := 0; i < x.Rows(); i++ {
		for j, v := range x.Row(i) {
			c := s.columns[j]
			var r float64
			switch {
			case c[0] == c[len(c)-1]:
				r = .5
			case v < c[0]:
				r = 0
			case v > c[len(c)-1]:
				r = 1
			default:
				k := sort.SearchFloat64s(c, v)
				if c[k] == v {
					r = rankAt(c, k)
				} else {
					lo, hi := c[k-1], c[k]
					d := hi - lo
					var f float64
					if math.IsInf(d, 0) {
						f = (v/2 - lo/2) / (hi/2 - lo/2)
					} else {
						f = (v - lo) / d
					}
					r = (1-f)*rankAt(c, k-1) + f*rankAt(c, k)
				}
			}
			out.Set(i, j, r)
		}
	}
	return out, nil
}
