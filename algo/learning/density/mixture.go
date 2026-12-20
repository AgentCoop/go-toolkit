package density

import (
	"context"
	"math"
	"math/rand"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/ds/matrix/dense"
)

// MixtureOptions configures a Gaussian mixture with diagonal covariance.
// Defaults: min(2,n) components, 100 EM updates, tolerance 1e-5 absolute
// change in mean log likelihood, positive variance floor 1e-6, 3 restarts.
// Each restart uses distinct seeded training rows as initial means.
type MixtureOptions struct {
	Components, MaxIterations, Restarts int
	Tolerance, VarianceFloor            float64
	Seed                                int64
}
type MixtureStats struct {
	Iterations        int
	MeanLogLikelihood float64
	Converged         bool
}
type GaussianMixture struct {
	means, variances dense.Matrix[float64]
	weights          []float64
	stats            MixtureStats
}

func (m *GaussianMixture) Means() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.means.Clone()
}
func (m *GaussianMixture) Variances() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.variances.Clone()
}
func (m *GaussianMixture) Weights() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.weights)
}
func (m *GaussianMixture) Stats() MixtureStats {
	if m == nil {
		return MixtureStats{}
	}
	return m.stats
}

func mixtureOptions(o MixtureOptions, n int) (MixtureOptions, error) {
	if o.Components == 0 {
		o.Components = min(2, n)
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 100
	}
	if o.Restarts == 0 {
		o.Restarts = 3
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-5
	}
	if o.VarianceFloor == 0 {
		o.VarianceFloor = 1e-6
	}
	if o.Components < 1 || o.Components > n || o.MaxIterations < 1 || o.Restarts < 1 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 || !check.Finite(o.VarianceFloor) || o.VarianceFloor <= 0 {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}

// FitGaussianMixture uses log-space responsibilities and diagonal-covariance
// expectation maximization. Variances are constrained below by VarianceFloor.
// A component with zero numerical responsibility is retained at zero weight.
// The best mean log likelihood across restarts determines the returned model.
// Nonconvergence returns the best finite model and ErrNoConvergence.
func FitGaussianMixture(ctx context.Context, x dense.Matrix[float64], o MixtureOptions) (*GaussianMixture, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	o, err := mixtureOptions(o, x.Rows())
	if err != nil {
		return nil, err
	}
	mean, err := check.ColumnMeans(x)
	if err != nil {
		return nil, err
	}
	variance := make([]float64, x.Cols())
	rootN := math.Sqrt(float64(x.Rows()))
	for i := 0; i < x.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for j, v := range x.Row(i) {
			d := v - mean[j]
			if math.IsInf(d, 0) {
				d = v/rootN - mean[j]/rootN
			} else {
				d /= rootN
			}
			variance[j] += d * d
		}
	}
	for j, v := range variance {
		variance[j] = max(o.VarianceFloor, v)
	}
	if err := check.Values(variance); err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(o.Seed))
	var best *GaussianMixture
	for r := 0; r < o.Restarts; r++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		means, err := dense.Zeros[float64](o.Components, x.Cols())
		if err != nil {
			return nil, learning.ErrDimension
		}
		vars, err := dense.Zeros[float64](o.Components, x.Cols())
		if err != nil {
			return nil, learning.ErrDimension
		}
		weights := make([]float64, o.Components)
		initial := rng.Perm(x.Rows())[:o.Components]
		for i, j := range initial {
			copy(means.Row(i), x.Row(j))
			copy(vars.Row(i), variance)
			weights[i] = 1 / float64(o.Components)
		}
		m := &GaussianMixture{means: means, variances: vars, weights: weights}
		if err := m.fit(ctx, x, o); err != nil {
			return nil, err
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

func (m *GaussianMixture) posterior(row, logs []float64) (float64, error) {
	for c, w := range m.weights {
		logp := math.Log(w)
		if w > 0 {
			for j, v := range row {
				mean, varc := m.means.At(c, j), m.variances.At(c, j)
				sd := math.Sqrt(varc)
				d := v - mean
				if math.IsInf(d, 0) {
					d = v/sd - mean/sd
				} else {
					d /= sd
				}
				logp -= 0.5 * (math.Log(2*math.Pi) + math.Log(varc) + d*d)
			}
		}
		logs[c] = logp
	}
	return mathx.NormalizeLogs(logs)
}

func (m *GaussianMixture) expectation(ctx context.Context, x, r dense.Matrix[float64]) (float64, error) {
	var mean float64
	for i := 0; i < x.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		logp, err := m.posterior(x.Row(i), r.Row(i))
		if err != nil {
			return 0, err
		}
		mean += logp / float64(x.Rows())
	}
	if !check.Finite(mean) {
		return 0, learning.ErrNonFinite
	}
	return mean, nil
}

func (m *GaussianMixture) update(ctx context.Context, x, r dense.Matrix[float64], floor float64) error {
	var total float64
	for c := range m.weights {
		if err := ctx.Err(); err != nil {
			return err
		}
		mass := 0.0
		for i := 0; i < x.Rows(); i++ {
			mass += r.At(i, c)
		}
		m.weights[c] = mass / float64(x.Rows())
		total += m.weights[c]
		if mass == 0 {
			continue
		}
		mean, varc := m.means.Row(c), m.variances.Row(c)
		clear(mean)
		clear(varc)
		for i := 0; i < x.Rows(); i++ {
			w := r.At(i, c) / mass
			for j, v := range x.Row(i) {
				mean[j] += w * v
			}
		}
		for i := 0; i < x.Rows(); i++ {
			w := math.Sqrt(r.At(i, c) / mass)
			if w == 0 {
				continue
			}
			for j, v := range x.Row(i) {
				d := v - mean[j]
				if math.IsInf(d, 0) {
					d = w*v - w*mean[j]
				} else {
					d *= w
				}
				varc[j] += d * d
			}
		}
		for j, v := range varc {
			varc[j] = max(v, floor)
		}
	}
	if !check.Finite(total) || total <= 0 {
		return learning.ErrNonFinite
	}
	for i := range m.weights {
		m.weights[i] /= total
	}
	if err := check.Values(m.means.Data()); err != nil {
		return err
	}
	return check.Values(m.variances.Data())
}

func (m *GaussianMixture) fit(ctx context.Context, x dense.Matrix[float64], o MixtureOptions) error {
	resp, err := dense.Zeros[float64](x.Rows(), len(m.weights))
	if err != nil {
		return learning.ErrDimension
	}
	previous, err := m.expectation(ctx, x, resp)
	if err != nil {
		return err
	}
	for i := 1; i <= o.MaxIterations; i++ {
		if err := m.update(ctx, x, resp, o.VarianceFloor); err != nil {
			return err
		}
		current, err := m.expectation(ctx, x, resp)
		if err != nil {
			return err
		}
		m.stats = MixtureStats{i, current, math.Abs(current-previous) <= o.Tolerance}
		if m.stats.Converged {
			return nil
		}
		previous = current
	}
	return nil
}

// PredictProba returns posterior component responsibilities. Component indices
// are arbitrary (not external class labels) and tied to the fitted model.
func (m *GaussianMixture) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || len(m.weights) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.means.Cols()); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.weights))
	if err != nil {
		return out, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		if _, err := m.posterior(x.Row(i), out.Row(i)); err != nil {
			return dense.Matrix[float64]{}, err
		}
	}
	return out, nil
}

func (m *GaussianMixture) Predict(x dense.Matrix[float64]) ([]int, error) {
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

// ScoreSamples returns natural log mixture density for each query row.
func (m *GaussianMixture) ScoreSamples(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil || len(m.weights) == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.means.Cols()); err != nil {
		return nil, err
	}
	out := make([]float64, x.Rows())
	logs := make([]float64, len(m.weights))
	for i := range out {
		v, err := m.posterior(x.Row(i), logs)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}
func (m *GaussianMixture) Density(x dense.Matrix[float64]) ([]float64, error) {
	out, err := m.ScoreSamples(x)
	if err != nil {
		return nil, err
	}
	for i, v := range out {
		out[i] = math.Exp(v)
	}
	if err := check.Values(out); err != nil {
		return nil, err
	}
	return out, nil
}
