package bayes

import (
	"context"
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/probability"
	"go-toolkit/ds/matrix/dense"
)

// VariationalOptions models independent N(0,PriorPrecision^-1) weights
// and Gamma(NoiseShape,NoiseRate) observation precision (shape-rate form).
// Defaults: prior precision, shape, rate = 1; iterations 200, tolerance 1e-7.
type VariationalOptions struct {
	PriorPrecision, NoiseShape, NoiseRate, Tolerance float64
	MaxIterations                                    int
	NoIntercept                                      bool
}
type VariationalStats struct {
	Iterations int
	Converged  bool
	ELBO       float64
}
type VariationalRegressor struct {
	posterior   linearPosterior
	opts        VariationalOptions
	shape, rate float64
	stats       VariationalStats
}

func viOptions(o VariationalOptions) (VariationalOptions, error) {
	if o.PriorPrecision == 0 {
		o.PriorPrecision = 1
	}
	if o.NoiseShape == 0 {
		o.NoiseShape = 1
	}
	if o.NoiseRate == 0 {
		o.NoiseRate = 1
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-7
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 200
	}
	if !check.Finite(o.PriorPrecision) || o.PriorPrecision <= 0 || !check.Finite(o.NoiseShape) || o.NoiseShape <= 0 || !check.Finite(o.NoiseRate) || o.NoiseRate <= 0 || !check.Finite(o.NoiseShape/o.NoiseRate) || o.NoiseShape/o.NoiseRate <= 0 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 || o.MaxIterations < 1 {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func evidenceLowerBound(ctx context.Context, p linearPosterior, n int, residual, shape, rate float64, o VariationalOptions) (float64, error) {
	tr, err := p.traceCovariance(ctx)
	if err != nil {
		return 0, err
	}
	d := float64(len(p.mean))
	eb := shape / rate
	elog := probability.Digamma(shape) - math.Log(rate)
	lg0, _ := math.Lgamma(o.NoiseShape)
	lg, _ := math.Lgamma(shape)
	likelihood := .5*float64(n)*(elog-math.Log(2*math.Pi)) - .5*eb*residual
	weightTerm := .5 * (d*(1+math.Log(o.PriorPrecision)) - p.factor.LogDet() - o.PriorPrecision*(bayesDot(p.mean, p.mean)+tr))
	gammaTerm := o.NoiseShape*math.Log(o.NoiseRate) - lg0 - shape*math.Log(rate) + lg + (o.NoiseShape-shape)*elog + (rate-o.NoiseRate)*eb
	v := likelihood + weightTerm + gammaTerm
	if !check.Finite(v) {
		return 0, learning.ErrNonFinite
	}
	return v, nil
}

// FitVariationalRegression uses coordinate-ascent mean-field variational
// Bayes q(weights)q(noise precision), with Gaussian and Gamma factors.
// Predictive moments integrate the noise precision factor rather than using
// 1/E[precision]. On iteration limit return a usable model and ErrNoConvergence.
func FitVariationalRegression(ctx context.Context, x dense.Matrix[float64], y []float64, o VariationalOptions) (*VariationalRegressor, error) {
	o, err := viOptions(o)
	if err != nil {
		return nil, err
	}
	g, cross, err := designStats(ctx, x, y, o.NoIntercept)
	if err != nil {
		return nil, err
	}
	shape := o.NoiseShape + .5*float64(len(y))
	beta := o.NoiseShape / o.NoiseRate
	if !check.Finite(shape) {
		return nil, learning.ErrNonFinite
	}
	prev := math.Inf(-1)
	var m *VariationalRegressor
	for i := 1; i <= o.MaxIterations; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		p, err := posteriorFit(ctx, g, cross, x.Cols(), o.NoIntercept, o.PriorPrecision, beta)
		if err != nil {
			return nil, err
		}
		residual, err := p.residual(ctx, x, y, true)
		if err != nil {
			return nil, err
		}
		rate := o.NoiseRate + .5*residual
		if !check.Finite(rate) || rate <= 0 {
			return nil, learning.ErrNonFinite
		}
		nextBeta := shape / rate
		if !check.Finite(nextBeta) || nextBeta <= 0 {
			return nil, learning.ErrNonFinite
		}
		elbo, err := evidenceLowerBound(ctx, p, len(y), residual, shape, rate, o)
		if err != nil {
			return nil, err
		}
		converged := i > 1 && math.Abs(elbo-prev) <= o.Tolerance*max(1, math.Abs(prev)) && math.Abs(nextBeta-beta) <= o.Tolerance*max(beta, nextBeta)
		m = &VariationalRegressor{p, o, shape, rate, VariationalStats{i, converged, elbo}}
		if converged {
			return m, nil
		}
		prev, beta = elbo, nextBeta
	}
	return m, learning.ErrNoConvergence
}
func (m *VariationalRegressor) Coefficients() []float64 {
	if m == nil {
		return nil
	}
	return m.posterior.coefficients()
}
func (m *VariationalRegressor) Intercept() float64 {
	if m == nil {
		return 0
	}
	return m.posterior.intercept()
}
func (m *VariationalRegressor) Stats() VariationalStats {
	if m == nil {
		return VariationalStats{}
	}
	return m.stats
}

// NoisePosterior returns the Gamma shape and rate.
func (m *VariationalRegressor) NoisePosterior() (float64, float64) {
	if m == nil {
		return 0, 0
	}
	return m.shape, m.rate
}
func (m *VariationalRegressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	a, _, err := m.posterior.predict(x, false, 0)
	return a, err
}
func (m *VariationalRegressor) PredictDistribution(x dense.Matrix[float64], observationNoise bool) ([]float64, []float64, error) {
	if m == nil || m.posterior.factor == nil {
		return nil, nil, learning.ErrNotFitted
	}
	noise := 0.
	if observationNoise {
		if m.shape <= 1 {
			return nil, nil, learning.ErrInvalidOption
		}
		noise = m.rate / (m.shape - 1)
		if !check.Finite(noise) {
			return nil, nil, learning.ErrNonFinite
		}
	}
	return m.posterior.predict(x, true, noise)
}
func (m *VariationalRegressor) PosteriorCovariance(ctx context.Context) (dense.Matrix[float64], error) {
	if m == nil {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return m.posterior.covariance(ctx)
}

type viState struct {
	Posterior   posteriorState
	Options     VariationalOptions
	Shape, Rate float64
	Stats       VariationalStats
}

func (m *VariationalRegressor) MarshalBinary() ([]byte, error) {
	if m == nil || m.posterior.factor == nil {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("bayes.variational-regression", viState{m.posterior.wire(), m.opts, m.shape, m.rate, m.stats})
}
func (m *VariationalRegressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s viState
	if err := modelio.Decode(b, "bayes.variational-regression", &s); err != nil {
		return err
	}
	o, err := viOptions(s.Options)
	if err != nil || o != s.Options || o.NoIntercept != s.Posterior.NoIntercept || !check.Finite(s.Shape) || s.Shape <= o.NoiseShape || !check.Finite(s.Rate) || s.Rate < o.NoiseRate || !check.Finite(s.Shape/s.Rate) || s.Shape/s.Rate <= 0 || s.Stats.Iterations < 1 || s.Stats.Iterations > o.MaxIterations || !check.Finite(s.Stats.ELBO) {
		return learning.ErrInvalidOption
	}
	p, err := restorePosterior(s.Posterior)
	if err != nil {
		return err
	}
	*m = VariationalRegressor{p, o, s.Shape, s.Rate, s.Stats}
	return nil
}
