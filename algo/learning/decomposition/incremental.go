package decomposition

import (
	"context"
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/statistics"
	"go-toolkit/compute"
	"go-toolkit/ds/matrix/dense"
)

// IncrementalPCAOptions retains Components singular directions (zero means
// all features). Truncation makes later subspace updates approximate.
type IncrementalPCAOptions struct{ Components int }
type IncrementalPCA struct {
	features, components int
	moments              []statistics.Moments
	singular             []float64
	pca                  PCA
}

func NewIncrementalPCA(features int, o IncrementalPCAOptions) (*IncrementalPCA, error) {
	if features < 1 || features > math.MaxInt/40 {
		return nil, learning.ErrDimension
	}
	if o.Components == 0 {
		o.Components = features
	}
	if o.Components < 1 || o.Components > features {
		return nil, learning.ErrInvalidOption
	}
	return &IncrementalPCA{features: features, components: o.Components, moments: make([]statistics.Moments, features)}, nil
}
func (m *IncrementalPCA) SamplesSeen() uint64 {
	if m == nil || len(m.moments) == 0 {
		return 0
	}
	return m.moments[0].Count()
}
func (m *IncrementalPCA) Mean() []float64 {
	if m == nil {
		return nil
	}
	return m.pca.Mean()
}
func (m *IncrementalPCA) Components() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.pca.Components()
}
func (m *IncrementalPCA) ExplainedVariance() []float64 {
	if m == nil {
		return nil
	}
	return m.pca.ExplainedVariance()
}
func (m *IncrementalPCA) ExplainedVarianceRatio() []float64 {
	if m == nil {
		return nil
	}
	return m.pca.ExplainedVarianceRatio()
}
func (m *IncrementalPCA) SingularValues() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.singular)
}
func (m *IncrementalPCA) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return m.pca.Transform(x)
}
func (m *IncrementalPCA) InverseTransform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return m.pca.InverseTransform(x)
}
func incrementalModel(moments []statistics.Moments, axes dense.Matrix[float64], singular []float64) (PCA, error) {
	n := moments[0].Count()
	mean := make([]float64, len(moments))
	totalNorm := 0.
	for j, v := range moments {
		mean[j] = v.Mean()
		totalNorm = math.Hypot(totalNorm, math.Sqrt(v.Snapshot().M2))
	}
	if !check.Finite(totalNorm) {
		return PCA{}, learning.ErrNonFinite
	}
	variance, ratio := make([]float64, len(singular)), make([]float64, len(singular))
	for j, s := range singular {
		if n > 1 {
			q := s / math.Sqrt(float64(n-1))
			variance[j] = q * q
		}
		if totalNorm > 0 {
			q := s / totalNorm
			ratio[j] = min(1, q*q)
		}
		if !check.Finite(variance[j]) || !check.Finite(ratio[j]) {
			return PCA{}, learning.ErrNonFinite
		}
	}
	return PCA{mean, axes, variance, ratio}, nil
}

// PartialFit merges prior retained scatter with the centered new batch and
// Chan's mean-shift correction. Symmetric pairs ±v/sqrt(2) encode each prior
// singular direction as zero-mean rows, so the existing compute-backed
// centered PCA can factor the compact scatter representation. No raw prior
// samples are kept. All state changes commit only after a successful update.
func (m *IncrementalPCA) PartialFit(ctx context.Context, e *compute.Execution, x dense.Matrix[float64]) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if m == nil || m.features == 0 {
		return learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return err
	}
	n := m.SamplesSeen()
	if uint64(x.Rows()) > math.MaxUint64-n {
		return learning.ErrInvalidOption
	}
	batch := make([]statistics.Moments, m.features)
	for i := 0; i < x.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		for j, v := range x.Row(i) {
			if err := batch[j].Add(v); err != nil {
				return learning.ErrNonFinite
			}
		}
	}
	moments := slices.Clone(m.moments)
	scatter := 0.
	for j, b := range batch {
		if err := moments[j].Merge(b); err != nil {
			return learning.ErrNonFinite
		}
		scatter = math.Hypot(scatter, math.Sqrt(moments[j].Snapshot().M2))
	}
	if !check.Finite(scatter) {
		return learning.ErrNonFinite
	}
	c := m.components
	singular := make([]float64, c)
	var axes dense.Matrix[float64]
	if scatter == 0 {
		// Exactly constant data has an arbitrary orthonormal null-space basis.
		var err error
		axes, err = dense.Zeros[float64](c, m.features)
		if err != nil {
			return learning.ErrDimension
		}
		for j := 0; j < c; j++ {
			axes.Set(j, j, 1)
		}
	} else {
		rows := x.Rows()
		if n > 0 {
			if c > (math.MaxInt-rows-2)/2 {
				return learning.ErrDimension
			}
			rows += 2*c + 2
		}
		rows = max(rows, c+1)
		summary, err := dense.Zeros[float64](rows, m.features)
		if err != nil {
			return learning.ErrDimension
		}
		for i := 0; i < x.Rows(); i++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			for j, v := range x.Row(i) {
				summary.Set(i, j, v-batch[j].Mean())
			}
		}
		if n > 0 {
			at := x.Rows()
			for k, s := range m.singular {
				q := s / math.Sqrt2
				for j, v := range m.pca.components.Row(k) {
					a := q * v
					summary.Set(at, j, a)
					summary.Set(at+1, j, -a)
				}
				at += 2
			}
			weight := math.Sqrt(float64(n)*(float64(x.Rows())/float64(n+uint64(x.Rows())))) / math.Sqrt2
			for j, v := range m.moments {
				d := v.Mean() - batch[j].Mean()
				a := weight * d
				summary.Set(at, j, a)
				summary.Set(at+1, j, -a)
			}
		}
		if err := check.Matrix(summary); err != nil {
			return err
		}
		p, err := FitPCA(ctx, e, summary, PCAOptions{Components: c})
		if err != nil {
			return err
		}
		axes = p.Components()
		for j, v := range p.ExplainedVariance() {
			singular[j] = math.Sqrt(v) * math.Sqrt(float64(rows-1))
		}
		if err := check.Values(singular); err != nil {
			return err
		}
	}
	p, err := incrementalModel(moments, axes, singular)
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	m.moments, m.singular, m.pca = moments, singular, p
	return nil
}

type incrementalState struct {
	Features, Components int
	Moments              []statistics.MomentState
	Axes                 modelio.Matrix
	Singular             []float64
}

func (m *IncrementalPCA) MarshalBinary() ([]byte, error) {
	if m == nil || m.features == 0 {
		return nil, learning.ErrNotFitted
	}
	moments := make([]statistics.MomentState, len(m.moments))
	for i, s := range m.moments {
		moments[i] = s.Snapshot()
	}
	return modelio.Encode("decomposition.incremental-pca", incrementalState{m.features, m.components, moments, modelio.Pack(m.pca.components), m.singular})
}
func (m *IncrementalPCA) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s incrementalState
	if err := modelio.Decode(b, "decomposition.incremental-pca", &s); err != nil {
		return err
	}
	if s.Features < 1 || s.Components < 1 || s.Components > s.Features || len(s.Moments) != s.Features {
		return learning.ErrInvalidOption
	}
	moments := make([]statistics.Moments, s.Features)
	n := s.Moments[0].Count
	total := 0.
	for i, v := range s.Moments {
		if v.Count != n {
			return learning.ErrInvalidOption
		}
		a, err := statistics.RestoreMoments(v)
		if err != nil {
			return learning.ErrInvalidOption
		}
		moments[i] = a
		total = math.Hypot(total, math.Sqrt(v.M2))
	}
	next := IncrementalPCA{features: s.Features, components: s.Components, moments: moments}
	if n == 0 {
		if s.Axes.Rows != 0 || s.Axes.Cols != 0 || len(s.Axes.Values) != 0 || len(s.Singular) != 0 {
			return learning.ErrInvalidOption
		}
	} else {
		axes, err := s.Axes.Unpack()
		if err != nil {
			return err
		}
		if axes.Rows() != s.Components || axes.Cols() != s.Features || !modelio.Vector(s.Singular, s.Components) || !check.Finite(total) {
			return learning.ErrInvalidOption
		}
		norm := 0.
		for i, v := range s.Singular {
			if v < 0 || i > 0 && v > s.Singular[i-1] || n == 1 && v != 0 {
				return learning.ErrInvalidOption
			}
			norm = math.Hypot(norm, v)
			// Orthonormality is required for a valid retained scatter representation.
			for j := 0; j <= i; j++ {
				d := icaDot(axes.Row(i), axes.Row(j))
				want := 0.
				if i == j {
					want = 1
				}
				if !check.Finite(d) || math.Abs(d-want) > 1e-7 {
					return learning.ErrInvalidOption
				}
			}
		}
		if total == 0 && norm != 0 || total > 0 && norm/total > 1+1e-7 {
			return learning.ErrInvalidOption
		}
		p, err := incrementalModel(moments, axes, s.Singular)
		if err != nil {
			return err
		}
		next.pca, next.singular = p, s.Singular
	}
	*m = next
	return nil
}
