package gaussianprocess

import (
	"context"
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/numeric/linalg/decomposition/host"
	"go-toolkit/algo/probability"
	"go-toolkit/ds/matrix/dense"
)

// ClassificationOptions controls Newton iterations for binary logistic GP
// Laplace inference. Defaults: jitter 1e-8, max 100, tolerance 1e-7.
type ClassificationOptions struct {
	Kernel            Kernel
	Jitter, Tolerance float64
	MaxIterations     int
}
type ClassificationStats struct {
	Iterations                                int
	Converged                                 bool
	LogPosterior, ApproxLogMarginalLikelihood float64
}
type Classifier struct {
	x            dense.Matrix[float64]
	alpha, sqrtW []float64
	opts         ClassificationOptions
	factor       *host.Cholesky
	stats        ClassificationStats
}

func classificationOptions(o ClassificationOptions) (ClassificationOptions, error) {
	k, err := kernelOptions(o.Kernel)
	if err != nil {
		return o, err
	}
	o.Kernel = k
	if o.Jitter == 0 {
		o.Jitter = 1e-8
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-7
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 100
	}
	if !check.Finite(o.Jitter) || o.Jitter <= 0 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 || o.MaxIterations < 1 {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func laplaceFactor(ctx context.Context, k dense.Matrix[float64], f []float64) ([]float64, []float64, *host.Cholesky, error) {
	n := len(f)
	p, w := make([]float64, n), make([]float64, n)
	for i, v := range f {
		p[i] = probability.Sigmoid(v)
		tail := probability.Sigmoid(-math.Abs(v))
		w[i] = math.Sqrt(tail * (1 - tail))
	}
	b, err := dense.Zeros[float64](n, n)
	if err != nil {
		return nil, nil, nil, learning.ErrDimension
	}
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, nil, nil, err
		}
		for j := 0; j <= i; j++ {
			v := (w[i] * k.At(i, j)) * w[j]
			if i == j {
				v++
			}
			b.Set(i, j, v)
			b.Set(j, i, v)
		}
	}
	factor, err := host.FactorCholesky(ctx, n, b.Data())
	if err != nil {
		return nil, nil, nil, err
	}
	return p, w, factor, nil
}
func logPosterior(y []int, a, f []float64) float64 {
	v := -.5 * dot(a, f)
	for i, z := range f {
		if y[i] == 1 {
			v -= probability.Softplus(-z)
		} else {
			v -= probability.Softplus(z)
		}
	}
	return v
}

// FitClassification maximizes the latent posterior by damped Newton steps.
// A finite usable model plus ErrNoConvergence is returned at the limit.
func FitClassification(ctx context.Context, x dense.Matrix[float64], y []int, o ClassificationOptions) (*Classifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	if len(y) != x.Rows() {
		return nil, learning.ErrDimension
	}
	for _, v := range y {
		if v != 0 && v != 1 {
			return nil, learning.ErrInvalidLabel
		}
	}
	o, err := classificationOptions(o)
	if err != nil {
		return nil, err
	}
	k, err := gram(ctx, x, o.Kernel, o.Jitter)
	if err != nil {
		return nil, err
	}
	n := x.Rows()
	a, f := make([]float64, n), make([]float64, n)
	value := logPosterior(y, a, f)
	stats := ClassificationStats{}
	for it := 1; it <= o.MaxIterations; it++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		p, w, bfac, err := laplaceFactor(ctx, k, f)
		if err != nil {
			return nil, err
		}
		b := make([]float64, n)
		for i := range b {
			b[i] = w[i]*w[i]*f[i] + float64(y[i]) - p[i]
		}
		kb := matvec(k, b)
		for i := range kb {
			kb[i] *= w[i]
		}
		solved, err := bfac.Solve(ctx, kb)
		if err != nil {
			return nil, err
		}
		candidate := make([]float64, n)
		for i := range b {
			candidate[i] = b[i] - w[i]*solved[i]
		}
		fa := matvec(k, candidate)
		if check.Values(candidate) != nil || check.Values(fa) != nil {
			return nil, learning.ErrNonFinite
		}
		// Backtrack in coefficient space; f=K*a is maintained exactly.
		accepted := false
		delta := 0.
		for step := 1.; step >= 1./1048576; step *= .5 {
			trial := make([]float64, n)
			for i := range trial {
				trial[i] = a[i] + step*(candidate[i]-a[i])
			}
			tf := matvec(k, trial)
			v := logPosterior(y, trial, tf)
			if check.Finite(v) && v >= value-1e-13*max(1, math.Abs(value)) {
				for i, z := range tf {
					delta = max(delta, math.Abs(z-f[i]))
				}
				a, f, value = trial, tf, v
				accepted = true
				break
			}
		}
		stats.Iterations = it
		if !accepted {
			break
		}
		residual := 0.
		for i, z := range f {
			residual = max(residual, math.Abs(float64(y[i])-probability.Sigmoid(z)-a[i]))
		}
		if delta <= o.Tolerance && residual <= o.Tolerance {
			stats.Converged = true
			break
		}
	}
	_, w, bfac, err := laplaceFactor(ctx, k, f)
	if err != nil {
		return nil, err
	}
	stats.LogPosterior = value
	stats.ApproxLogMarginalLikelihood = value - .5*bfac.LogDet()
	if !check.Finite(stats.ApproxLogMarginalLikelihood) {
		return nil, learning.ErrNonFinite
	}
	m := &Classifier{x.Clone(), a, w, o, bfac, stats}
	if !stats.Converged {
		return m, learning.ErrNoConvergence
	}
	return m, nil
}
func (m *Classifier) Stats() ClassificationStats {
	if m == nil {
		return ClassificationStats{}
	}
	return m.stats
}

// LatentDistribution returns Laplace-approximated mean and variance.
func (m *Classifier) LatentDistribution(x dense.Matrix[float64]) ([]float64, []float64, error) {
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
		out[i] = dot(k, m.alpha)
		for j := range k {
			k[j] *= m.sqrtW[j]
		}
		if err := m.factor.Whiten(k, k); err != nil {
			return nil, nil, err
		}
		d, err := variance(m.opts.Kernel.eval(x.Row(i), x.Row(i)), dot(k, k))
		if err != nil {
			return nil, nil, err
		}
		v[i] = d
	}
	if check.Values(out) != nil {
		return nil, nil, learning.ErrNonFinite
	}
	return out, v, nil
}

// PredictProba approximates the logistic-normal integral using
// sigmoid(mean/sqrt(1+pi*variance/8)).
func (m *Classifier) PredictProba(x dense.Matrix[float64]) ([]float64, error) {
	a, v, err := m.LatentDistribution(x)
	if err != nil {
		return nil, err
	}
	for i, z := range a {
		a[i] = probability.Sigmoid(z / math.Sqrt(1+(math.Pi/8)*v[i]))
	}
	return a, nil
}
func (m *Classifier) Predict(x dense.Matrix[float64]) ([]int, error) {
	p, err := m.PredictProba(x)
	if err != nil {
		return nil, err
	}
	y := make([]int, len(p))
	for i, v := range p {
		if v >= .5 {
			y[i] = 1
		}
	}
	return y, nil
}

type classificationState struct {
	X       modelio.Matrix
	Alpha   []float64
	Options ClassificationOptions
	Stats   ClassificationStats
}

func (m *Classifier) MarshalBinary() ([]byte, error) {
	if m == nil || m.factor == nil {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("gaussianprocess.classification", classificationState{modelio.Pack(m.x), m.alpha, m.opts, m.stats})
}
func (m *Classifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s classificationState
	if err := modelio.Decode(b, "gaussianprocess.classification", &s); err != nil {
		return err
	}
	x, err := s.X.Unpack()
	if err != nil {
		return err
	}
	o, err := classificationOptions(s.Options)
	if err != nil || o != s.Options || !modelio.Vector(s.Alpha, x.Rows()) || s.Stats.Iterations < 1 || s.Stats.Iterations > o.MaxIterations || !check.Finite(s.Stats.LogPosterior) || !check.Finite(s.Stats.ApproxLogMarginalLikelihood) {
		return learning.ErrInvalidOption
	}
	ctx := context.Background()
	k, err := gram(ctx, x, o.Kernel, o.Jitter)
	if err != nil {
		return err
	}
	f := matvec(k, s.Alpha)
	if err := check.Values(f); err != nil {
		return err
	}
	_, w, bfac, err := laplaceFactor(ctx, k, f)
	if err != nil {
		return err
	}
	if math.Abs(s.Stats.ApproxLogMarginalLikelihood-(s.Stats.LogPosterior-.5*bfac.LogDet())) > 1e-7*max(1, math.Abs(s.Stats.ApproxLogMarginalLikelihood)) {
		return learning.ErrInvalidOption
	}
	*m = Classifier{x, s.Alpha, w, o, bfac, s.Stats}
	return nil
}
