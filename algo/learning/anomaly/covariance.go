package anomaly

import (
	"context"
	"math"
	"slices"
	"sort"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/numeric/linalg/decomposition/host"
	"go-toolkit/ds/matrix/dense"
)

// RobustCovarianceOptions configures an iteratively trimmed covariance model.
// Defaults: SupportFraction=.75, ridge=1e-6, MaxIterations=50.
// Contamination=0 uses 10% empirical contamination (the 90th percentile).
type RobustCovarianceOptions struct {
	SupportFraction, Regularization, Contamination float64
	MaxIterations                                  int
}
type RobustCovarianceStats struct {
	Iterations int
	Converged  bool
}
type RobustCovariance struct {
	mean    []float64
	cov     dense.Matrix[float64]
	factor  *host.Cholesky
	support []int
	limit   float64
	stats   RobustCovarianceStats
}

func (m *RobustCovariance) Mean() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.mean)
}
func (m *RobustCovariance) Covariance() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.cov.Clone()
}
func (m *RobustCovariance) Support() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.support)
}
func (m *RobustCovariance) Threshold() float64 {
	if m == nil {
		return 0
	}
	return m.limit
}
func (m *RobustCovariance) Stats() RobustCovarianceStats {
	if m == nil {
		return RobustCovarianceStats{}
	}
	return m.stats
}
func median(v []float64) float64 {
	sort.Float64s(v)
	i := len(v) / 2
	if len(v)%2 == 1 {
		return v[i]
	}
	return .5*v[i-1] + .5*v[i]
}
func selectSupport(scores []float64, h int) []int {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool {
		return scores[idx[i]] < scores[idx[j]] || scores[idx[i]] == scores[idx[j]] && idx[i] < idx[j]
	})
	out := slices.Clone(idx[:h])
	sort.Ints(out)
	return out
}

// FitRobustCovariance initializes with median/MAD distances, then repeatedly
// refits a ridge-regularized covariance to the smallest Mahalanobis distances.
// It is a deterministic trimmed-covariance heuristic, not a global MCD solver.
func FitRobustCovariance(ctx context.Context, x dense.Matrix[float64], o RobustCovarianceOptions) (*RobustCovariance, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	n, p := x.Rows(), x.Cols()
	if n < 2 {
		return nil, learning.ErrDimension
	}
	if o.SupportFraction == 0 {
		o.SupportFraction = .75
	}
	if o.Regularization == 0 {
		o.Regularization = 1e-6
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 50
	}
	if o.Contamination == 0 {
		o.Contamination = .1
	}
	if !check.Finite(o.SupportFraction) || o.SupportFraction < .5 || o.SupportFraction > 1 || !check.Finite(o.Regularization) || o.Regularization <= 0 || !validContamination(o.Contamination) || o.MaxIterations < 1 {
		return nil, learning.ErrInvalidOption
	}
	h := min(n, max(2, int(math.Ceil(o.SupportFraction*float64(n)))))
	v := make([]float64, n)
	scores := make([]float64, n)
	for j := 0; j < p; j++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for i := range v {
			v[i] = x.At(i, j)
		}
		med := median(v)
		for i := range v {
			v[i] = math.Abs(x.At(i, j) - med)
		}
		if err := check.Values(v); err != nil {
			return nil, err
		}
		sd := max(median(v), math.Sqrt(o.Regularization))
		for i := range scores {
			scores[i] = math.Hypot(scores[i], (x.At(i, j)-med)/sd)
		}
	}
	if err := check.Values(scores); err != nil {
		return nil, err
	}
	support := selectSupport(scores, h)
	weights := make([]float64, n)
	for it := 1; it <= o.MaxIterations; it++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		clear(weights)
		for _, i := range support {
			weights[i] = 1
		}
		mean, cov, factor, err := mathx.Covariance(ctx, x, weights, o.Regularization)
		if err != nil {
			return nil, err
		}
		m := &RobustCovariance{mean, cov, factor, support, 0, RobustCovarianceStats{it, false}}
		scores, err = m.ScoreSamplesContext(ctx, x)
		if err != nil {
			return nil, err
		}
		m.limit = threshold(scores, o.Contamination, 0)
		next := selectSupport(scores, h)
		if slices.Equal(next, support) {
			m.stats.Converged = true
			return m, nil
		}
		if it == o.MaxIterations {
			return m, learning.ErrNoConvergence
		}
		support = next
	}
	return nil, learning.ErrNoConvergence
}
func (m *RobustCovariance) ScoreSamples(x dense.Matrix[float64]) ([]float64, error) {
	return m.ScoreSamplesContext(context.Background(), x)
}
func (m *RobustCovariance) ScoreSamplesContext(ctx context.Context, x dense.Matrix[float64]) ([]float64, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if m == nil || m.factor == nil {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, len(m.mean)); err != nil {
		return nil, err
	}
	s := make([]float64, x.Rows())
	scratch := make([]float64, len(m.mean))
	for i := range s {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		v, err := mathx.Mahalanobis(x.Row(i), m.mean, scratch, m.factor)
		if err != nil {
			return nil, err
		}
		s[i] = v
	}
	return s, nil
}
func (m *RobustCovariance) Predict(x dense.Matrix[float64]) ([]int, error) {
	s, err := m.ScoreSamples(x)
	if err != nil {
		return nil, err
	}
	return labels(s, m.limit), nil
}

type robustState struct {
	Mean       []float64
	Covariance modelio.Matrix
	Support    []int
	Threshold  float64
	Stats      RobustCovarianceStats
}

func (m *RobustCovariance) MarshalBinary() ([]byte, error) {
	if m == nil || m.factor == nil {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("anomaly.robust-covariance", robustState{m.mean, modelio.Pack(m.cov), m.support, m.limit, m.stats})
}
func (m *RobustCovariance) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s robustState
	if err := modelio.Decode(b, "anomaly.robust-covariance", &s); err != nil {
		return err
	}
	cov, err := s.Covariance.Unpack()
	if err != nil {
		return err
	}
	if cov.Rows() != cov.Cols() || !modelio.Vector(s.Mean, cov.Rows()) || len(s.Support) < 2 || s.Stats.Iterations < 1 || validThreshold(s.Threshold) != nil {
		return learning.ErrInvalidOption
	}
	for i, v := range s.Support {
		if v < 0 || i > 0 && v <= s.Support[i-1] {
			return learning.ErrInvalidOption
		}
	}
	f, err := host.FactorCholesky(context.Background(), cov.Rows(), cov.Data())
	if err != nil {
		return err
	}
	*m = RobustCovariance{s.Mean, cov, f, s.Support, s.Threshold, s.Stats}
	return nil
}
