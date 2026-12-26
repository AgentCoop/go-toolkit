package preprocessing

import (
	"context"
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/statistics"
	"go-toolkit/ds/matrix/dense"
	"go-toolkit/ds/matrix/sparse/csr"
)

// OnlineStandardScaler uses mergeable population moments. NoCenter preserves
// implicit zeros and enables CSR transformation.
type OnlineStandardScaler struct {
	moments  []statistics.Moments
	noCenter bool
}
type OnlineStandardScalerOptions struct{ NoCenter bool }

func NewOnlineStandardScaler(features int, o OnlineStandardScalerOptions) (*OnlineStandardScaler, error) {
	if features < 1 || features > math.MaxInt/40 {
		return nil, learning.ErrDimension
	}
	return &OnlineStandardScaler{make([]statistics.Moments, features), o.NoCenter}, nil
}
func (m *OnlineStandardScaler) SamplesSeen() uint64 {
	if m == nil || len(m.moments) == 0 {
		return 0
	}
	return m.moments[0].Count()
}
func (m *OnlineStandardScaler) Mean() []float64 {
	if m.SamplesSeen() == 0 {
		return nil
	}
	v := make([]float64, len(m.moments))
	for i, s := range m.moments {
		v[i] = s.Mean()
	}
	return v
}
func (m *OnlineStandardScaler) Scale() []float64 {
	if m.SamplesSeen() == 0 {
		return nil
	}
	v := make([]float64, len(m.moments))
	for i, s := range m.moments {
		v[i] = math.Sqrt(s.PopulationVariance())
		if v[i] == 0 {
			v[i] = 1
		}
	}
	return v
}
func (m *OnlineStandardScaler) PartialFit(ctx context.Context, x dense.Matrix[float64]) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if m == nil || len(m.moments) == 0 {
		return learning.ErrNotFitted
	}
	if err := check.Prediction(x, len(m.moments)); err != nil {
		return err
	}
	next := slices.Clone(m.moments)
	for i := 0; i < x.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		for j, v := range x.Row(i) {
			if err := next[j].Add(v); err != nil {
				return learning.ErrNonFinite
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	m.moments = next
	return nil
}

// PartialFitSparse combines moments for the explicit entries of each column
// with its implicit zero block in O(NNZ+P). It never materializes dense rows.
func (m *OnlineStandardScaler) PartialFitSparse(ctx context.Context, x *csr.Matrix[float64]) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if m == nil || len(m.moments) == 0 {
		return learning.ErrNotFitted
	}
	if x == nil || x.Rows() < 1 || x.Cols() != len(m.moments) {
		return learning.ErrDimension
	}
	batch := make([]statistics.Moments, len(m.moments))
	for k := 0; k < x.NNZ(); k++ {
		if k%4096 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if err := batch[x.Column(k)].Add(x.Value(k)); err != nil {
			return learning.ErrNonFinite
		}
	}
	next := slices.Clone(m.moments)
	for j := range batch {
		if err := ctx.Err(); err != nil {
			return err
		}
		zero := uint64(x.Rows()) - batch[j].Count()
		z, err := statistics.RestoreMoments(statistics.MomentState{Count: zero})
		if err != nil {
			return learning.ErrNonFinite
		}
		if err := batch[j].Merge(z); err != nil {
			return learning.ErrNonFinite
		}
		if err := next[j].Merge(batch[j]); err != nil {
			return learning.ErrNonFinite
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	m.moments = next
	return nil
}
func (m *OnlineStandardScaler) transform(x dense.Matrix[float64], inverse bool) (dense.Matrix[float64], error) {
	var z dense.Matrix[float64]
	if m.SamplesSeen() == 0 {
		return z, learning.ErrNotFitted
	}
	if err := check.Prediction(x, len(m.moments)); err != nil {
		return z, err
	}
	means, scale := m.Mean(), m.Scale()
	out := x.Clone()
	for i := 0; i < out.Rows(); i++ {
		for j, v := range out.Row(i) {
			a := means[j]
			if m.noCenter {
				a = 0
			}
			if inverse {
				v = math.FMA(v, scale[j], a)
			} else {
				v = (v - a) / scale[j]
			}
			if !check.Finite(v) {
				return z, learning.ErrNonFinite
			}
			out.Set(i, j, v)
		}
	}
	return out, nil
}
func (m *OnlineStandardScaler) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	return m.transform(x, false)
}
func (m *OnlineStandardScaler) InverseTransform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	return m.transform(x, true)
}
func (m *OnlineStandardScaler) sparse(x *csr.Matrix[float64], inverse bool) (*csr.Matrix[float64], error) {
	if m.SamplesSeen() == 0 {
		return nil, learning.ErrNotFitted
	}
	if !m.noCenter {
		return nil, learning.ErrInvalidOption
	}
	if x == nil || x.Rows() < 1 || x.Cols() != len(m.moments) {
		return nil, learning.ErrDimension
	}
	offsets, indices, values := x.Arrays()
	scale := m.Scale()
	for i, v := range values {
		if inverse {
			v *= scale[indices[i]]
		} else {
			v /= scale[indices[i]]
		}
		if !check.Finite(v) {
			return nil, learning.ErrNonFinite
		}
		values[i] = v
	}
	return csr.New(x.Rows(), x.Cols(), offsets, indices, values)
}
func (m *OnlineStandardScaler) TransformSparse(x *csr.Matrix[float64]) (*csr.Matrix[float64], error) {
	return m.sparse(x, false)
}
func (m *OnlineStandardScaler) InverseTransformSparse(x *csr.Matrix[float64]) (*csr.Matrix[float64], error) {
	return m.sparse(x, true)
}

type scalerOnlineState struct {
	Moments  []statistics.MomentState
	NoCenter bool
}

func (m *OnlineStandardScaler) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.moments) == 0 {
		return nil, learning.ErrNotFitted
	}
	v := make([]statistics.MomentState, len(m.moments))
	for i, s := range m.moments {
		v[i] = s.Snapshot()
	}
	return modelio.Encode("preprocessing.online-standard", scalerOnlineState{v, m.noCenter})
}
func (m *OnlineStandardScaler) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s scalerOnlineState
	if err := modelio.Decode(b, "preprocessing.online-standard", &s); err != nil {
		return err
	}
	if len(s.Moments) == 0 {
		return learning.ErrInvalidOption
	}
	v := make([]statistics.Moments, len(s.Moments))
	for i, a := range s.Moments {
		if a.Count != s.Moments[0].Count {
			return learning.ErrInvalidOption
		}
		q, err := statistics.RestoreMoments(a)
		if err != nil {
			return learning.ErrInvalidOption
		}
		v[i] = q
	}
	*m = OnlineStandardScaler{v, s.NoCenter}
	return nil
}
