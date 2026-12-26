package svm

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
)

// SVROptions configures epsilon-insensitive C-SVR with an unregularized
// intercept, box constraint C, and Linear or RBF kernel. Epsilon=0 is valid.
// Other zero values use the same defaults as binary C-SVM.
type SVROptions struct {
	Kernel                       Kernel
	C, Gamma, Epsilon, Tolerance float64
	MaxIterations                int
}
type Regressor struct {
	features              int
	options               SVROptions
	support               dense.Matrix[float64]
	coefficients, weights []float64
	bias                  float64
	stats                 Stats
}

func (m *Regressor) Stats() Stats {
	if m == nil {
		return Stats{}
	}
	return m.stats
}
func (m *Regressor) Intercept() float64 {
	if m == nil {
		return 0
	}
	return m.bias
}
func (m *Regressor) SupportVectorCount() int {
	if m == nil {
		return 0
	}
	return len(m.coefficients)
}
func (m *Regressor) DualCoefficients() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.coefficients)
}
func (m *Regressor) SupportVectors() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.support.Clone()
}
func (m *Regressor) Coefficients() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.weights)
}
func svrOptions(o SVROptions, p int) (SVROptions, Options, error) {
	v, err := options(Options{Kernel: o.Kernel, C: o.C, Gamma: o.Gamma, Tolerance: o.Tolerance, MaxIterations: o.MaxIterations}, p)
	if err != nil {
		return o, v, err
	}
	if !check.Finite(o.Epsilon) || o.Epsilon < 0 {
		return o, v, learning.ErrInvalidOption
	}
	o.C, o.Gamma, o.Tolerance, o.MaxIterations = v.C, v.Gamma, v.Tolerance, v.MaxIterations
	return o, v, nil
}
func (m *Regressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil || m.features == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return nil, err
	}
	_, o, err := svrOptions(m.options, m.features)
	if err != nil {
		return nil, err
	}
	out := make([]float64, x.Rows())
	for i := range out {
		v := m.bias
		if o.Kernel == Linear {
			for j, a := range x.Row(i) {
				v += a * m.weights[j]
			}
		} else {
			for j, c := range m.coefficients {
				v += c * kernel(m.support.Row(j), x.Row(i), o)
			}
		}
		out[i] = v
	}
	if err := check.Values(out); err != nil {
		return nil, err
	}
	return out, nil
}

// svrStep minimizes the dual along beta_i += t, beta_j -= t. The
// directional derivative is piecewise linear with jumps at sign changes.
func svrStep(a, b, epsilon, derivative, curvature, limit float64) float64 {
	events := [2]float64{math.Inf(1), math.Inf(1)}
	if a < 0 {
		events[0] = -a
	}
	if b > 0 {
		events[1] = b
	}
	if events[0] > events[1] {
		events[0], events[1] = events[1], events[0]
	}
	start := 0.
	d := derivative
	for _, event := range events {
		end := min(event, limit)
		if d >= 0 {
			return start
		}
		if curvature > 0 && -d/curvature <= end-start {
			return start - d/curvature
		}
		if end == limit {
			return limit
		}
		d += curvature*(end-start) + 2*epsilon
		start = end
	}
	return limit
}

// FitRegressor solves the epsilon-SVR dual in signed coefficients using
// equality-preserving pair updates. A dense Gram matrix is retained only
// during training. A finite usable model plus ErrNoConvergence is returned
// on iteration limit or numerical stagnation.
func FitRegressor(ctx context.Context, x dense.Matrix[float64], y []float64, o SVROptions) (*Regressor, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return nil, err
	}
	o, ko, err := svrOptions(o, x.Cols())
	if err != nil {
		return nil, err
	}
	n := x.Rows()
	gram, err := dense.Zeros[float64](n, n)
	if err != nil {
		return nil, learning.ErrDimension
	}
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for j := 0; j <= i; j++ {
			v := kernel(x.Row(i), x.Row(j), ko)
			if !check.Finite(v) {
				return nil, learning.ErrNonFinite
			}
			gram.Set(i, j, v)
			gram.Set(j, i, v)
		}
	}
	beta, g := make([]float64, n), make([]float64, n)
	for i, v := range y {
		g[i] = -v
	}
	recompute := func() error {
		for i, v := range y {
			if err := ctx.Err(); err != nil {
				return err
			}
			z := -v
			for j, b := range beta {
				z += gram.At(i, j) * b
			}
			g[i] = z
		}
		return check.Values(g)
	}
	extremes := func() (i, j int, lo, hi float64) {
		i, j = -1, -1
		lo, hi = math.Inf(1), math.Inf(-1)
		for k, b := range beta {
			if b < o.C {
				d := g[k] + o.Epsilon
				if b < 0 {
					d = g[k] - o.Epsilon
				}
				if d < lo {
					lo, i = d, k
				}
			}
			if b > -o.C {
				d := g[k] - o.Epsilon
				if b > 0 {
					d = g[k] + o.Epsilon
				}
				if d > hi {
					hi, j = d, k
				}
			}
		}
		return
	}
	stats := Stats{}
	for stats.Iterations < o.MaxIterations {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		i, j, lo, hi := extremes()
		if i < 0 || j < 0 || !check.Finite(hi-lo) {
			return nil, learning.ErrNonFinite
		}
		if hi-lo <= o.Tolerance {
			if err := recompute(); err != nil {
				return nil, err
			}
			i, j, lo, hi = extremes()
			if hi-lo <= o.Tolerance {
				break
			}
		}
		if i == j {
			break
		}
		bound := min(o.C-beta[i], o.C+beta[j])
		h := gram.At(i, i) + gram.At(j, j) - 2*gram.At(i, j)
		if !check.Finite(h) {
			return nil, learning.ErrNonFinite
		}
		t := svrStep(beta[i], beta[j], o.Epsilon, lo-hi, max(0, h), bound)
		if !check.Finite(t) || t <= 0 || beta[i]+t == beta[i] || beta[j]-t == beta[j] {
			break
		}
		beta[i] = min(o.C, beta[i]+t)
		beta[j] = max(-o.C, beta[j]-t)
		for k := range g {
			g[k] += t * (gram.At(k, i) - gram.At(k, j))
		}
		if err := check.Values(g); err != nil {
			return nil, err
		}
		stats.Iterations++
		if stats.Iterations%512 == 0 {
			if err := recompute(); err != nil {
				return nil, err
			}
		}
	}
	if err := recompute(); err != nil {
		return nil, err
	}
	i, j, lo, hi := extremes()
	if i < 0 || j < 0 || !check.Finite(hi-lo) {
		return nil, learning.ErrNonFinite
	}
	stats.KKTGap = max(0, hi-lo)
	stats.Converged = stats.KKTGap <= o.Tolerance
	m := &Regressor{features: x.Cols(), options: o, bias: -(lo/2 + hi/2), stats: stats}
	if !check.Finite(m.bias) {
		return nil, learning.ErrNonFinite
	}
	indices := []int{}
	for i, v := range beta {
		if v != 0 {
			indices = append(indices, i)
			m.coefficients = append(m.coefficients, v)
		}
	}
	if len(indices) > 0 {
		m.support, err = dense.Zeros[float64](len(indices), x.Cols())
		if err != nil {
			return nil, learning.ErrDimension
		}
		for i, j := range indices {
			copy(m.support.Row(i), x.Row(j))
		}
	}
	if o.Kernel == Linear {
		m.weights = make([]float64, x.Cols())
		for i, c := range m.coefficients {
			for j, v := range m.support.Row(i) {
				m.weights[j] += c * v
			}
		}
		if err := check.Values(m.weights); err != nil {
			return nil, err
		}
	}
	if !stats.Converged {
		return m, learning.ErrNoConvergence
	}
	return m, nil
}

type svrState struct {
	Features              int
	Options               SVROptions
	Support               modelio.Matrix
	Coefficients, Weights []float64
	Bias                  float64
	Stats                 Stats
}

func (m *Regressor) MarshalBinary() ([]byte, error) {
	if m == nil || m.features == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("svm.regressor", svrState{m.features, m.options, modelio.Pack(m.support), m.coefficients, m.weights, m.bias, m.stats})
}
func (m *Regressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s svrState
	if err := modelio.Decode(b, "svm.regressor", &s); err != nil {
		return err
	}
	if s.Features < 1 || !check.Finite(s.Bias) || s.Stats.Iterations < 0 || !check.Finite(s.Stats.KKTGap) || s.Stats.KKTGap < 0 || check.Values(s.Coefficients) != nil {
		return learning.ErrInvalidOption
	}
	o, _, err := svrOptions(s.Options, s.Features)
	if err != nil || o != s.Options {
		return learning.ErrInvalidOption
	}
	var v dense.Matrix[float64]
	if len(s.Coefficients) > 0 {
		v, err = s.Support.Unpack()
		if err != nil {
			return err
		}
		if v.Rows() != len(s.Coefficients) || v.Cols() != s.Features {
			return learning.ErrDimension
		}
	} else if s.Support.Rows != 0 || s.Support.Cols != 0 || len(s.Support.Values) != 0 {
		return learning.ErrDimension
	}
	for _, c := range s.Coefficients {
		if math.Abs(c) > o.C {
			return learning.ErrInvalidOption
		}
	}
	if o.Kernel == Linear {
		if !modelio.Vector(s.Weights, s.Features) {
			return learning.ErrDimension
		}
	} else if len(s.Weights) != 0 {
		return learning.ErrDimension
	}
	*m = Regressor{s.Features, o, v, s.Coefficients, s.Weights, s.Bias, s.Stats}
	return nil
}
