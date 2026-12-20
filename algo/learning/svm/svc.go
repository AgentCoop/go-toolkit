// Package svm implements support vector machines.
package svm

import (
	"context"
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/ds/matrix/dense"
)

type Kernel uint8

const (
	Linear Kernel = iota
	RBF
)

// Options configures a binary soft-margin C-SVM with an unregularized bias.
// Defaults are C=1, tolerance=1e-4, maximum 100000 pair updates. RBF uses
// exp(-Gamma*||x-z||²), with Gamma=1/features when zero. Linear ignores Gamma.
type Options struct {
	Kernel              Kernel
	C, Gamma, Tolerance float64
	MaxIterations       int
}

type Stats struct {
	Iterations int
	KKTGap     float64
	Converged  bool
}

// Classifier is a fitted binary C-SVM. Sorted class labels correspond to
// negative and positive decision scores. Scores are not probabilities.
type Classifier struct {
	features     int
	classes      []int
	options      Options
	support      dense.Matrix[float64]
	coefficients []float64 // signed dual coefficients
	weights      []float64 // primal linear weights, when applicable
	bias         float64
	stats        Stats
}

func (m *Classifier) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}
func (m *Classifier) Stats() Stats {
	if m == nil {
		return Stats{}
	}
	return m.stats
}
func (m *Classifier) Intercept() float64 {
	if m == nil {
		return 0
	}
	return m.bias
}
func (m *Classifier) SupportVectorCount() int {
	if m == nil {
		return 0
	}
	return len(m.coefficients)
}

// DualCoefficients returns signed coefficients aligned with SupportVectors.
func (m *Classifier) DualCoefficients() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.coefficients)
}
func (m *Classifier) SupportVectors() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.support.Clone()
}

// Coefficients returns primal weights for a linear kernel, nil for RBF.
func (m *Classifier) Coefficients() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.weights)
}

func options(o Options, p int) (Options, error) {
	if o.C == 0 {
		o.C = 1
	}
	if o.Gamma == 0 {
		o.Gamma = 1 / float64(p)
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-4
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 100000
	}
	if o.Kernel > RBF || !check.Finite(o.C) || o.C <= 0 || !check.Finite(o.Gamma) || o.Gamma <= 0 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 || o.MaxIterations < 1 {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func kernel(a, b []float64, o Options) float64 {
	if o.Kernel == RBF {
		return math.Exp(-mathx.ScaledSquaredDistance(a, b, 1/math.Sqrt(o.Gamma)))
	}
	var v float64
	for i, x := range a {
		v += x * b[i]
	}
	return v
}

// FitClassifier solves the dual with deterministic maximum-violating-pair
// coordinate updates (SMO). A dense Gram matrix costs O(n²) memory and
// O(n²*p) construction; this is intended for small/medium datasets.
// If the iteration limit or numerical stagnation prevents convergence, a
// usable model and ErrNoConvergence are returned.
func FitClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, o Options) (*Classifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, encoded, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	if len(classes) != 2 {
		return nil, learning.ErrInvalidLabel
	}
	o, err = options(o, x.Cols())
	if err != nil {
		return nil, err
	}
	n := x.Rows()
	gram, err := dense.Zeros[float64](n, n)
	if err != nil {
		return nil, learning.ErrDimension
	}
	y, lower, upper := make([]float64, n), make([]float64, n), make([]float64, n)
	for i, c := range encoded {
		y[i] = 2*float64(c) - 1
		if c == 0 {
			lower[i] = -o.C
		} else {
			upper[i] = o.C
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for j := 0; j <= i; j++ {
			v := kernel(x.Row(i), x.Row(j), o)
			if !check.Finite(v) {
				return nil, learning.ErrNonFinite
			}
			gram.Set(i, j, v)
			gram.Set(j, i, v)
		}
	}
	// beta_i = y_i*alpha_i, with sum(beta)=0 and signed box bounds.
	// scores = K*beta; the dual gradient is y-scores.
	beta, scores := make([]float64, n), make([]float64, n)
	recompute := func() error {
		clear(scores)
		for i, b := range beta {
			if b == 0 {
				continue
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			for j, v := range gram.Row(i) {
				scores[j] += b * v
			}
		}
		return check.Values(scores)
	}
	extremes := func() (i, j int, hi, lo float64) {
		i, j = -1, -1
		hi, lo = math.Inf(-1), math.Inf(1)
		for k, b := range beta {
			g := y[k] - scores[k]
			if b < upper[k] && g > hi {
				i, hi = k, g
			}
			if b > lower[k] && g < lo {
				j, lo = k, g
			}
		}
		return
	}
	stats := Stats{}
	for stats.Iterations < o.MaxIterations {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		i, j, hi, lo := extremes()
		if i < 0 || j < 0 || !check.Finite(hi-lo) {
			return nil, learning.ErrNonFinite
		}
		if hi-lo <= o.Tolerance {
			// Verify the candidate against freshly accumulated scores, not only
			// incremental updates that may have drifted.
			if err := recompute(); err != nil {
				return nil, err
			}
			i, j, hi, lo = extremes()
			if i < 0 || j < 0 || !check.Finite(hi-lo) {
				return nil, learning.ErrNonFinite
			}
			if hi-lo <= o.Tolerance {
				break
			}
		}
		limit := min(upper[i]-beta[i], beta[j]-lower[j])
		eta := (gram.At(i, i) - gram.At(i, j)) + (gram.At(j, j) - gram.At(i, j))
		if !check.Finite(eta) {
			return nil, learning.ErrNonFinite
		}
		step := limit
		if eta > 0 {
			step = min(limit, (hi-lo)/eta)
		}
		if step <= 0 || beta[i]+step == beta[i] || beta[j]-step == beta[j] {
			break
		}
		oldI, oldJ := beta[i], beta[j]
		beta[i] = min(upper[i], oldI+step)
		beta[j] = max(lower[j], oldJ-step)
		di, dj := beta[i]-oldI, beta[j]-oldJ
		for k, a := range gram.Row(i) {
			// Use the actual rounded coefficient changes.
			scores[k] += di*a + dj*gram.At(j, k)
		}
		stats.Iterations++
		if err := check.Values(scores); err != nil {
			return nil, err
		}
		if stats.Iterations%1024 == 0 {
			if err := recompute(); err != nil {
				return nil, err
			}
		}
	}
	if err := recompute(); err != nil {
		return nil, err
	}
	i, j, hi, lo := extremes()
	if i < 0 || j < 0 || !check.Finite(hi-lo) {
		return nil, learning.ErrNonFinite
	}
	stats.KKTGap = max(0, hi-lo)
	stats.Converged = stats.KKTGap <= o.Tolerance
	m := &Classifier{features: x.Cols(), classes: classes, options: o, bias: hi/2 + lo/2, stats: stats}
	indices := make([]int, 0, n)
	for i, b := range beta {
		if b != 0 {
			indices = append(indices, i)
			m.coefficients = append(m.coefficients, b)
		}
	}
	if len(indices) > 0 {
		m.support, err = dense.Zeros[float64](len(indices), x.Cols())
		if err != nil {
			return nil, learning.ErrDimension
		}
		for k, i := range indices {
			copy(m.support.Row(k), x.Row(i))
		}
	}
	if o.Kernel == Linear {
		m.weights = make([]float64, x.Cols())
		for i, b := range m.coefficients {
			for j, v := range m.support.Row(i) {
				m.weights[j] += b * v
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

// DecisionFunction returns the signed margin. Linear prediction uses the
// primal coefficient vector; RBF evaluates the stored support vectors.
func (m *Classifier) DecisionFunction(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil || m.features == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return nil, err
	}
	out := make([]float64, x.Rows())
	for i := range out {
		out[i] = m.bias
		if m.options.Kernel == Linear {
			for j, v := range x.Row(i) {
				out[i] += v * m.weights[j]
			}
		} else {
			for j, b := range m.coefficients {
				out[i] += b * kernel(m.support.Row(j), x.Row(i), m.options)
			}
		}
	}
	if err := check.Values(out); err != nil {
		return nil, err
	}
	return out, nil
}
func (m *Classifier) Predict(x dense.Matrix[float64]) ([]int, error) {
	margins, err := m.DecisionFunction(x)
	if err != nil {
		return nil, err
	}
	out := make([]int, len(margins))
	for i, v := range margins {
		out[i] = m.classes[0]
		if v >= 0 {
			out[i] = m.classes[1]
		}
	}
	return out, nil
}
