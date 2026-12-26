package bayes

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

// BayesianLinearOptions assumes independent zero-mean Gaussian priors on
// every coefficient (including the intercept), with known Gaussian noise.
// PriorPrecision and NoiseVariance default to 1.
type BayesianLinearOptions struct {
	PriorPrecision, NoiseVariance float64
	NoIntercept                   bool
}
type linearPosterior struct {
	features    int
	noIntercept bool
	mean        []float64
	precision   dense.Matrix[float64]
	factor      *host.Cholesky
}
type BayesianRegressor struct {
	posterior   linearPosterior
	opts        BayesianLinearOptions
	logEvidence float64
}

func bayesLinearOptions(o BayesianLinearOptions) (BayesianLinearOptions, error) {
	if o.PriorPrecision == 0 {
		o.PriorPrecision = 1
	}
	if o.NoiseVariance == 0 {
		o.NoiseVariance = 1
	}
	if !check.Finite(o.PriorPrecision) || o.PriorPrecision <= 0 || !check.Finite(o.NoiseVariance) || o.NoiseVariance <= 0 || !check.Finite(1/o.NoiseVariance) {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func designRow(row, dst []float64, noIntercept bool) {
	copy(dst, row)
	if !noIntercept {
		dst[len(dst)-1] = 1
	}
}
func bayesDot(a, b []float64) float64 {
	v := 0.
	for j, x := range a {
		v = math.FMA(x, b[j], v)
	}
	return v
}
func designStats(ctx context.Context, x dense.Matrix[float64], y []float64, noIntercept bool) (dense.Matrix[float64], []float64, error) {
	var zero dense.Matrix[float64]
	if err := check.Context(ctx); err != nil {
		return zero, nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return zero, nil, err
	}
	p := x.Cols()
	d := p
	if !noIntercept {
		if p == math.MaxInt {
			return zero, nil, learning.ErrDimension
		}
		d++
	}
	g, err := dense.Zeros[float64](d, d)
	if err != nil {
		return zero, nil, learning.ErrDimension
	}
	cross, row := make([]float64, d), make([]float64, d)
	for i, b := range y {
		if err := ctx.Err(); err != nil {
			return zero, nil, err
		}
		designRow(x.Row(i), row, noIntercept)
		for j, v := range row {
			cross[j] = math.FMA(v, b, cross[j])
			for k := 0; k <= j; k++ {
				g.Row(j)[k] = math.FMA(v, row[k], g.At(j, k))
			}
		}
	}
	for j := 0; j < d; j++ {
		for k := 0; k < j; k++ {
			g.Set(k, j, g.At(j, k))
		}
	}
	if check.Values(g.Data()) != nil || check.Values(cross) != nil {
		return zero, nil, learning.ErrNonFinite
	}
	return g, cross, nil
}
func posteriorFit(ctx context.Context, g dense.Matrix[float64], cross []float64, features int, noIntercept bool, alpha, beta float64) (linearPosterior, error) {
	var zero linearPosterior
	d := g.Rows()
	a := g.Clone()
	rhs := make([]float64, d)
	if !check.Finite(beta) || beta <= 0 {
		return zero, learning.ErrNonFinite
	}
	for i := 0; i < d; i++ {
		if err := ctx.Err(); err != nil {
			return zero, err
		}
		rhs[i] = beta * cross[i]
		for j, v := range a.Row(i) {
			v *= beta
			if i == j {
				v += alpha
			}
			a.Set(i, j, v)
		}
	}
	if check.Values(a.Data()) != nil || check.Values(rhs) != nil {
		return zero, learning.ErrNonFinite
	}
	f, err := host.FactorCholesky(ctx, d, a.Data())
	if err != nil {
		return zero, err
	}
	m, err := f.Solve(ctx, rhs)
	if err != nil {
		return zero, err
	}
	return linearPosterior{features, noIntercept, m, a, f}, nil
}
func (p linearPosterior) coefficients() []float64 {
	if p.factor == nil {
		return nil
	}
	return slices.Clone(p.mean[:p.features])
}
func (p linearPosterior) intercept() float64 {
	if p.factor == nil || p.noIntercept {
		return 0
	}
	return p.mean[p.features]
}
func (p linearPosterior) predict(x dense.Matrix[float64], wantVariance bool, noise float64) ([]float64, []float64, error) {
	if p.factor == nil {
		return nil, nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, p.features); err != nil {
		return nil, nil, err
	}
	out := make([]float64, x.Rows())
	var variance []float64
	if wantVariance {
		variance = make([]float64, x.Rows())
	}
	row := make([]float64, len(p.mean))
	for i := range out {
		designRow(x.Row(i), row, p.noIntercept)
		out[i] = bayesDot(p.mean, row)
		if wantVariance {
			if err := p.factor.Whiten(row, row); err != nil {
				return nil, nil, err
			}
			variance[i] = bayesDot(row, row) + noise
		}
	}
	if check.Values(out) != nil || check.Values(variance) != nil {
		return nil, nil, learning.ErrNonFinite
	}
	return out, variance, nil
}
func (p linearPosterior) covariance(ctx context.Context) (dense.Matrix[float64], error) {
	var zero dense.Matrix[float64]
	if err := check.Context(ctx); err != nil {
		return zero, err
	}
	if p.factor == nil {
		return zero, learning.ErrNotFitted
	}
	d := len(p.mean)
	a, err := dense.Zeros[float64](d, d)
	if err != nil {
		return zero, learning.ErrDimension
	}
	rhs := make([]float64, d)
	for i := 0; i < d; i++ {
		if err := ctx.Err(); err != nil {
			return zero, err
		}
		rhs[i] = 1
		v, err := p.factor.Solve(ctx, rhs)
		if err != nil {
			return zero, err
		}
		rhs[i] = 0
		for j := 0; j <= i; j++ {
			a.Set(j, i, v[j])
			a.Set(i, j, v[j])
		}
	}
	return a, nil
}
func (p linearPosterior) residual(ctx context.Context, x dense.Matrix[float64], y []float64, uncertainty bool) (float64, error) {
	row := make([]float64, len(p.mean))
	v := 0.
	for i, b := range y {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		designRow(x.Row(i), row, p.noIntercept)
		d := b - bayesDot(p.mean, row)
		v = math.FMA(d, d, v)
		if uncertainty {
			if err := p.factor.Whiten(row, row); err != nil {
				return 0, err
			}
			v += bayesDot(row, row)
		}
	}
	if !check.Finite(v) {
		return 0, learning.ErrNonFinite
	}
	return v, nil
}
func (p linearPosterior) traceCovariance(ctx context.Context) (float64, error) {
	row := make([]float64, len(p.mean))
	v := 0.
	for j := range row {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		clear(row)
		row[j] = 1
		if err := p.factor.Whiten(row, row); err != nil {
			return 0, err
		}
		v += bayesDot(row, row)
	}
	if !check.Finite(v) {
		return 0, learning.ErrNonFinite
	}
	return v, nil
}

// FitBayesianRegression computes the conjugate Gaussian posterior without
// explicitly inverting the precision matrix. The intercept is regularized.
func FitBayesianRegression(ctx context.Context, x dense.Matrix[float64], y []float64, o BayesianLinearOptions) (*BayesianRegressor, error) {
	o, err := bayesLinearOptions(o)
	if err != nil {
		return nil, err
	}
	g, cross, err := designStats(ctx, x, y, o.NoIntercept)
	if err != nil {
		return nil, err
	}
	beta := 1 / o.NoiseVariance
	p, err := posteriorFit(ctx, g, cross, x.Cols(), o.NoIntercept, o.PriorPrecision, beta)
	if err != nil {
		return nil, err
	}
	residual, err := p.residual(ctx, x, y, false)
	if err != nil {
		return nil, err
	}
	evidence := -.5 * (float64(len(y))*(math.Log(2*math.Pi)+math.Log(o.NoiseVariance)) + p.factor.LogDet() - float64(len(p.mean))*math.Log(o.PriorPrecision) + beta*residual + o.PriorPrecision*bayesDot(p.mean, p.mean))
	if !check.Finite(evidence) {
		return nil, learning.ErrNonFinite
	}
	return &BayesianRegressor{p, o, evidence}, nil
}
func (m *BayesianRegressor) Coefficients() []float64 {
	if m == nil {
		return nil
	}
	return m.posterior.coefficients()
}
func (m *BayesianRegressor) Intercept() float64 {
	if m == nil {
		return 0
	}
	return m.posterior.intercept()
}
func (m *BayesianRegressor) LogEvidence() float64 {
	if m == nil {
		return 0
	}
	return m.logEvidence
}
func (m *BayesianRegressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	a, _, err := m.posterior.predict(x, false, 0)
	return a, err
}
func (m *BayesianRegressor) PredictDistribution(x dense.Matrix[float64], observationNoise bool) ([]float64, []float64, error) {
	if m == nil {
		return nil, nil, learning.ErrNotFitted
	}
	noise := 0.
	if observationNoise {
		noise = m.opts.NoiseVariance
	}
	return m.posterior.predict(x, true, noise)
}
func (m *BayesianRegressor) PosteriorCovariance(ctx context.Context) (dense.Matrix[float64], error) {
	if m == nil {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	return m.posterior.covariance(ctx)
}

type posteriorState struct {
	Features    int
	NoIntercept bool
	Mean        []float64
	Precision   modelio.Matrix
}

func (p linearPosterior) wire() posteriorState {
	return posteriorState{p.features, p.noIntercept, p.mean, modelio.Pack(p.precision)}
}
func restorePosterior(s posteriorState) (linearPosterior, error) {
	var zero linearPosterior
	d := s.Features
	if !s.NoIntercept {
		if d == math.MaxInt {
			return zero, learning.ErrDimension
		}
		d++
	}
	a, err := s.Precision.Unpack()
	if err != nil {
		return zero, err
	}
	if s.Features < 1 || d != a.Rows() || d != a.Cols() || !modelio.Vector(s.Mean, d) {
		return zero, learning.ErrInvalidOption
	}
	f, err := host.FactorCholesky(context.Background(), d, a.Data())
	if err != nil {
		return zero, err
	}
	return linearPosterior{s.Features, s.NoIntercept, s.Mean, a, f}, nil
}

type bayesRegressionState struct {
	Posterior   posteriorState
	Options     BayesianLinearOptions
	LogEvidence float64
}

func (m *BayesianRegressor) MarshalBinary() ([]byte, error) {
	if m == nil || m.posterior.factor == nil {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("bayes.linear-regression", bayesRegressionState{m.posterior.wire(), m.opts, m.logEvidence})
}
func (m *BayesianRegressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s bayesRegressionState
	if err := modelio.Decode(b, "bayes.linear-regression", &s); err != nil {
		return err
	}
	o, err := bayesLinearOptions(s.Options)
	if err != nil || o != s.Options || o.NoIntercept != s.Posterior.NoIntercept || !check.Finite(s.LogEvidence) {
		return learning.ErrInvalidOption
	}
	p, err := restorePosterior(s.Posterior)
	if err != nil {
		return err
	}
	*m = BayesianRegressor{p, o, s.LogEvidence}
	return nil
}
