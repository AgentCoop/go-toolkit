package gaussianprocess

import (
	"context"
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/numeric/linalg/decomposition/host"
	"go-toolkit/ds/matrix/dense"
)

// RegressionOptions uses a constant prior mean, Gaussian observation noise
// variance (default 1e-6) and numerical Jitter (default 1e-10).
type RegressionOptions struct {
	Kernel                      Kernel
	Mean, NoiseVariance, Jitter float64
}
type Regressor struct {
	x             dense.Matrix[float64]
	y, alpha      []float64
	opts          RegressionOptions
	factor        *host.Cholesky
	logLikelihood float64
}

func regressionOptions(o RegressionOptions) (RegressionOptions, error) {
	k, err := kernelOptions(o.Kernel)
	if err != nil {
		return o, err
	}
	o.Kernel = k
	if o.NoiseVariance == 0 {
		o.NoiseVariance = 1e-6
	}
	if o.Jitter == 0 {
		o.Jitter = 1e-10
	}
	if !check.Finite(o.Mean) || !check.Finite(o.NoiseVariance) || o.NoiseVariance <= 0 || !check.Finite(o.Jitter) || o.Jitter <= 0 || !check.Finite(o.NoiseVariance+o.Jitter) {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}

// FitRegression fits an exact Cholesky Gaussian process with fixed kernel
// hyperparameters (no automatic marginal-likelihood optimization).
func FitRegression(ctx context.Context, x dense.Matrix[float64], y []float64, o RegressionOptions) (*Regressor, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return nil, err
	}
	o, err := regressionOptions(o)
	if err != nil {
		return nil, err
	}
	a, err := gram(ctx, x, o.Kernel, o.NoiseVariance+o.Jitter)
	if err != nil {
		return nil, err
	}
	f, err := host.FactorCholesky(ctx, a.Rows(), a.Data())
	if err != nil {
		return nil, err
	}
	centered := make([]float64, len(y))
	for i, v := range y {
		centered[i] = v - o.Mean
	}
	if err := check.Values(centered); err != nil {
		return nil, err
	}
	alpha, err := f.Solve(ctx, centered)
	if err != nil {
		return nil, err
	}
	ll := -.5 * (dot(centered, alpha) + f.LogDet() + float64(len(y))*math.Log(2*math.Pi))
	if !check.Finite(ll) {
		return nil, learning.ErrNonFinite
	}
	return &Regressor{x.Clone(), slices.Clone(y), alpha, o, f, ll}, nil
}
func (m *Regressor) LogMarginalLikelihood() float64 {
	if m == nil {
		return 0
	}
	return m.logLikelihood
}
func (m *Regressor) Options() RegressionOptions {
	if m == nil {
		return RegressionOptions{}
	}
	return m.opts
}
func (m *Regressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil || m.factor == nil {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.x.Cols()); err != nil {
		return nil, err
	}
	out, k := make([]float64, x.Rows()), make([]float64, m.x.Rows())
	for i := range out {
		if err := cross(m.opts.Kernel, m.x, x.Row(i), k); err != nil {
			return nil, err
		}
		out[i] = m.opts.Mean + dot(k, m.alpha)
	}
	if err := check.Values(out); err != nil {
		return nil, err
	}
	return out, nil
}

// PredictDistribution returns latent posterior means and marginal variances.
// Set observationNoise to add the learned observation noise, not jitter.
func (m *Regressor) PredictDistribution(x dense.Matrix[float64], observationNoise bool) ([]float64, []float64, error) {
	if m == nil || m.factor == nil {
		return nil, nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.x.Cols()); err != nil {
		return nil, nil, err
	}
	out, v, k := make([]float64, x.Rows()), make([]float64, x.Rows()), make([]float64, m.x.Rows())
	for i := range out {
		if err := cross(m.opts.Kernel, m.x, x.Row(i), k); err != nil {
			return nil, nil, err
		}
		out[i] = m.opts.Mean + dot(k, m.alpha)
		if err := m.factor.Whiten(k, k); err != nil {
			return nil, nil, err
		}
		d, err := variance(m.opts.Kernel.eval(x.Row(i), x.Row(i)), dot(k, k))
		if err != nil {
			return nil, nil, err
		}
		if observationNoise {
			d += m.opts.NoiseVariance
		}
		v[i] = d
	}
	if check.Values(out) != nil || check.Values(v) != nil {
		return nil, nil, learning.ErrNonFinite
	}
	return out, v, nil
}

// PredictCovariance returns the joint posterior covariance over query rows.
func (m *Regressor) PredictCovariance(ctx context.Context, x dense.Matrix[float64], observationNoise bool) (dense.Matrix[float64], error) {
	var z dense.Matrix[float64]
	if err := check.Context(ctx); err != nil {
		return z, err
	}
	if m == nil || m.factor == nil {
		return z, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.x.Cols()); err != nil {
		return z, err
	}
	w, err := dense.Zeros[float64](x.Rows(), m.x.Rows())
	if err != nil {
		return z, learning.ErrDimension
	}
	a, err := dense.Zeros[float64](x.Rows(), x.Rows())
	if err != nil {
		return z, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return z, err
		}
		row := w.Row(i)
		if err := cross(m.opts.Kernel, m.x, x.Row(i), row); err != nil {
			return z, err
		}
		if err := m.factor.Whiten(row, row); err != nil {
			return z, err
		}
		for j := 0; j <= i; j++ {
			prior, reduction := m.opts.Kernel.eval(x.Row(i), x.Row(j)), dot(row, w.Row(j))
			v := prior - reduction
			if i == j {
				v, err = variance(prior, reduction)
				if err != nil {
					return z, err
				}
				if observationNoise {
					v += m.opts.NoiseVariance
				}
			}
			if !check.Finite(v) {
				return z, learning.ErrNonFinite
			}
			a.Set(i, j, v)
			a.Set(j, i, v)
		}
	}
	return a, nil
}

type regressionState struct {
	X       modelio.Matrix
	Y       []float64
	Options RegressionOptions
}

func (m *Regressor) MarshalBinary() ([]byte, error) {
	if m == nil || m.factor == nil {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("gaussianprocess.regression", regressionState{modelio.Pack(m.x), m.y, m.opts})
}
func (m *Regressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s regressionState
	if err := modelio.Decode(b, "gaussianprocess.regression", &s); err != nil {
		return err
	}
	x, err := s.X.Unpack()
	if err != nil {
		return err
	}
	o, err := regressionOptions(s.Options)
	if err != nil || o != s.Options {
		return learning.ErrInvalidOption
	}
	next, err := FitRegression(context.Background(), x, s.Y, o)
	if err != nil {
		return err
	}
	*m = *next
	return nil
}
