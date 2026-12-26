package density

import (
	"context"
	"math"
	"math/rand"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/numeric/linalg/decomposition/host"
	"go-toolkit/ds/matrix/dense"
)

// FullMixtureOptions uses full covariance matrices with diagonal
// Regularization (default 1e-6). Other defaults match MixtureOptions.
type FullMixtureOptions struct {
	Components, MaxIterations, Restarts int
	Tolerance, Regularization           float64
	Seed                                int64
}
type FullGaussianMixture struct {
	means       dense.Matrix[float64]
	covariances []dense.Matrix[float64]
	factors     []*host.Cholesky
	weights     []float64
	stats       MixtureStats
}

func (m *FullGaussianMixture) Means() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.means.Clone()
}
func (m *FullGaussianMixture) Covariances() []dense.Matrix[float64] {
	if m == nil {
		return nil
	}
	v := make([]dense.Matrix[float64], len(m.covariances))
	for i, c := range m.covariances {
		v[i] = c.Clone()
	}
	return v
}
func (m *FullGaussianMixture) Weights() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.weights)
}
func (m *FullGaussianMixture) Stats() MixtureStats {
	if m == nil {
		return MixtureStats{}
	}
	return m.stats
}

// FitFullGaussianMixture uses regularized EM with Cholesky log densities,
// log-sum-exp responsibilities, seeded independent restarts, and a detached
// model. Empty components retain their parameters and receive zero weight.
func FitFullGaussianMixture(ctx context.Context, x dense.Matrix[float64], o FullMixtureOptions) (*FullGaussianMixture, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	v, err := mixtureOptions(MixtureOptions{Components: o.Components, MaxIterations: o.MaxIterations, Restarts: o.Restarts, Tolerance: o.Tolerance, VarianceFloor: o.Regularization, Seed: o.Seed}, x.Rows())
	if err != nil {
		return nil, err
	}
	_, cov, f, err := mathx.Covariance(ctx, x, nil, v.VarianceFloor)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(v.Seed))
	var best *FullGaussianMixture
	for restart := 0; restart < v.Restarts; restart++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		means, err := dense.Zeros[float64](v.Components, x.Cols())
		if err != nil {
			return nil, learning.ErrDimension
		}
		m := &FullGaussianMixture{means: means, covariances: make([]dense.Matrix[float64], v.Components), factors: make([]*host.Cholesky, v.Components), weights: make([]float64, v.Components)}
		for i, j := range rng.Perm(x.Rows())[:v.Components] {
			copy(m.means.Row(i), x.Row(j))
			m.covariances[i] = cov
			m.factors[i] = f
			m.weights[i] = 1 / float64(v.Components)
		}
		resp, err := dense.Zeros[float64](x.Rows(), v.Components)
		if err != nil {
			return nil, learning.ErrDimension
		}
		previous, err := m.expectation(ctx, x, resp)
		if err != nil {
			return nil, err
		}
		weights := make([]float64, x.Rows())
		for i := 1; i <= v.MaxIterations; i++ {
			total := 0.
			for c := range m.weights {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				mass := 0.
				for j := range weights {
					weights[j] = resp.At(j, c)
					mass += weights[j]
				}
				m.weights[c] = mass / float64(x.Rows())
				total += m.weights[c]
				if mass == 0 {
					continue
				}
				mean, cov, f, err := mathx.Covariance(ctx, x, weights, v.VarianceFloor)
				if err != nil {
					return nil, err
				}
				copy(m.means.Row(c), mean)
				m.covariances[c], m.factors[c] = cov, f
			}
			if !check.Finite(total) || total <= 0 {
				return nil, learning.ErrNonFinite
			}
			for j := range m.weights {
				m.weights[j] /= total
			}
			cur, err := m.expectation(ctx, x, resp)
			if err != nil {
				return nil, err
			}
			m.stats = MixtureStats{i, cur, math.Abs(cur-previous) <= v.Tolerance}
			if m.stats.Converged {
				break
			}
			previous = cur
		}
		if best == nil || m.stats.MeanLogLikelihood > best.stats.MeanLogLikelihood || m.stats.MeanLogLikelihood == best.stats.MeanLogLikelihood && m.stats.Converged && !best.stats.Converged {
			best = m
		}
	}
	if !best.stats.Converged {
		return best, learning.ErrNoConvergence
	}
	return best, nil
}
func (m *FullGaussianMixture) posterior(row, logs, scratch []float64) (float64, error) {
	for c, w := range m.weights {
		if w == 0 {
			logs[c] = math.Inf(-1)
			continue
		}
		d, err := mathx.Mahalanobis(row, m.means.Row(c), scratch, m.factors[c])
		if err != nil {
			return 0, err
		}
		logs[c] = math.Log(w) - .5*float64(len(row))*math.Log(2*math.Pi) - .5*m.factors[c].LogDet() - .5*d
	}
	return mathx.NormalizeLogs(logs)
}
func (m *FullGaussianMixture) expectation(ctx context.Context, x, resp dense.Matrix[float64]) (float64, error) {
	scratch := make([]float64, x.Cols())
	mean := 0.
	for i := 0; i < x.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		v, err := m.posterior(x.Row(i), resp.Row(i), scratch)
		if err != nil {
			return 0, err
		}
		mean += v / float64(x.Rows())
	}
	if !check.Finite(mean) {
		return 0, learning.ErrNonFinite
	}
	return mean, nil
}
func (m *FullGaussianMixture) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || !m.means.Valid() {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.means.Cols()); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.weights))
	if err != nil {
		return out, learning.ErrDimension
	}
	scratch := make([]float64, x.Cols())
	for i := 0; i < x.Rows(); i++ {
		if _, err = m.posterior(x.Row(i), out.Row(i), scratch); err != nil {
			return dense.Matrix[float64]{}, err
		}
	}
	return out, nil
}
func (m *FullGaussianMixture) Predict(x dense.Matrix[float64]) ([]int, error) {
	p, err := m.PredictProba(x)
	if err != nil {
		return nil, err
	}
	out := make([]int, x.Rows())
	for i := range out {
		out[i] = mathx.Argmax(p.Row(i))
	}
	return out, nil
}
func (m *FullGaussianMixture) ScoreSamples(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil || !m.means.Valid() {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.means.Cols()); err != nil {
		return nil, err
	}
	out, logs, scratch := make([]float64, x.Rows()), make([]float64, len(m.weights)), make([]float64, x.Cols())
	for i := range out {
		v, err := m.posterior(x.Row(i), logs, scratch)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}
func (m *FullGaussianMixture) Density(x dense.Matrix[float64]) ([]float64, error) {
	v, err := m.ScoreSamples(x)
	if err != nil {
		return nil, err
	}
	for i, z := range v {
		v[i] = math.Exp(z)
	}
	if err := check.Values(v); err != nil {
		return nil, err
	}
	return v, nil
}

type fullMixtureState struct {
	Means       modelio.Matrix
	Covariances []modelio.Matrix
	Weights     []float64
	Stats       MixtureStats
}

func (m *FullGaussianMixture) MarshalBinary() ([]byte, error) {
	if m == nil || !m.means.Valid() {
		return nil, learning.ErrNotFitted
	}
	c := make([]modelio.Matrix, len(m.covariances))
	for i, v := range m.covariances {
		c[i] = modelio.Pack(v)
	}
	return modelio.Encode("density.full_mixture", fullMixtureState{modelio.Pack(m.means), c, m.weights, m.stats})
}
func (m *FullGaussianMixture) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s fullMixtureState
	if err := modelio.Decode(b, "density.full_mixture", &s); err != nil {
		return err
	}
	means, err := s.Means.Unpack()
	if err != nil {
		return err
	}
	if len(s.Covariances) != means.Rows() || !modelio.Probabilities(s.Weights, means.Rows()) || s.Stats.Iterations < 1 || !check.Finite(s.Stats.MeanLogLikelihood) {
		return learning.ErrInvalidOption
	}
	cov := make([]dense.Matrix[float64], means.Rows())
	factors := make([]*host.Cholesky, means.Rows())
	for i, v := range s.Covariances {
		c, err := v.Unpack()
		if err != nil {
			return err
		}
		if c.Rows() != means.Cols() || c.Cols() != means.Cols() {
			return learning.ErrDimension
		}
		f, err := host.FactorCholesky(context.Background(), c.Rows(), c.Data())
		if err != nil {
			return err
		}
		cov[i], factors[i] = c, f
	}
	*m = FullGaussianMixture{means, cov, factors, s.Weights, s.Stats}
	return nil
}
