package svm

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
)

// LinearOptions configures a native primal squared-hinge SVM. Each one-vs-rest
// head minimizes ||w||²/2 + C/(2*n)*sum(max(0,1-y*f(x))²).
// The intercept is unpenalized. Default C=1, iterations=2000, tolerance=1e-6.
type LinearOptions struct {
	C, Tolerance  float64
	NoIntercept   bool
	MaxIterations int
}
type LinearStats struct {
	Iterations   int
	GradientNorm float64
	Converged    bool
}
type LinearClassifier struct {
	classes []int
	weights dense.Matrix[float64]
	bias    []float64
	stats   []LinearStats
}

func (m *LinearClassifier) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}
func (m *LinearClassifier) Coefficients() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.weights.Clone()
}
func (m *LinearClassifier) Intercepts() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.bias)
}
func (m *LinearClassifier) Stats() []LinearStats {
	if m == nil {
		return nil
	}
	return slices.Clone(m.stats)
}
func (m *LinearClassifier) DecisionFunction(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || !m.weights.Valid() {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.weights.Cols()); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.classes))
	if err != nil {
		return out, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		for c, b := range m.bias {
			v := b
			for j, a := range x.Row(i) {
				v += a * m.weights.At(c, j)
			}
			out.Set(i, c, v)
		}
	}
	if err := check.Values(out.Data()); err != nil {
		return dense.Matrix[float64]{}, err
	}
	return out, nil
}
func (m *LinearClassifier) Predict(x dense.Matrix[float64]) ([]int, error) {
	v, err := m.DecisionFunction(x)
	if err != nil {
		return nil, err
	}
	out := make([]int, x.Rows())
	for i := range out {
		out[i] = m.classes[mathx.Argmax(v.Row(i))]
	}
	return out, nil
}

// FitLinearClassifier supports arbitrary multiclass labels with one-vs-rest
// heads and O(classes*features) fitted storage, without an N-by-N Gram matrix.
func FitLinearClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, o LinearOptions) (*LinearClassifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, y, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	if len(classes) < 2 {
		return nil, learning.ErrInvalidLabel
	}
	if o.C == 0 {
		o.C = 1
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-6
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 2000
	}
	if !check.Finite(o.C) || o.C <= 0 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 || o.MaxIterations < 1 {
		return nil, learning.ErrInvalidOption
	}
	k, p := len(classes), x.Cols()
	width := p
	if !o.NoIntercept {
		if p == math.MaxInt {
			return nil, learning.ErrDimension
		}
		width++
	}
	weights, err := dense.Zeros[float64](k, p)
	if err != nil {
		return nil, learning.ErrDimension
	}
	m := &LinearClassifier{classes, weights, make([]float64, k), make([]LinearStats, k)}
	all := true
	scale := o.C / float64(x.Rows())
	for c := 0; c < k; c++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		w := make([]float64, width)
		objective := func(w, g []float64) float64 {
			clear(g)
			value := 0.
			for j := 0; j < p; j++ {
				value += .5 * w[j] * w[j]
				g[j] = w[j]
			}
			for i, cl := range y {
				if ctx.Err() != nil {
					return math.Inf(1)
				}
				target := -1.
				if cl == c {
					target = 1
				}
				z := 0.
				if !o.NoIntercept {
					z = w[p]
				}
				for j, v := range x.Row(i) {
					z += v * w[j]
				}
				if !check.Finite(z) {
					return math.Inf(1)
				}
				r := max(0, 1-target*z)
				value += (.5 * scale * r) * r
				d := -scale * target * r
				for j, v := range x.Row(i) {
					g[j] += d * v
				}
				if !o.NoIntercept {
					g[p] += d
				}
			}
			return value
		}
		st, e := mathx.MinimizeSmooth(ctx, w, o.MaxIterations, o.Tolerance, objective)
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if e != nil && e != learning.ErrNoConvergence {
			return nil, e
		}
		all = all && st.Converged
		copy(m.weights.Row(c), w[:p])
		if !o.NoIntercept {
			m.bias[c] = w[p]
		}
		m.stats[c] = LinearStats{st.Iterations, st.GradientNorm, st.Converged}
	}
	if !all {
		return m, learning.ErrNoConvergence
	}
	return m, nil
}

type linearState struct {
	Classes []int
	Weights modelio.Matrix
	Bias    []float64
	Stats   []LinearStats
}

func (m *LinearClassifier) MarshalBinary() ([]byte, error) {
	if m == nil || !m.weights.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("svm.linear_classifier", linearState{m.classes, modelio.Pack(m.weights), m.bias, m.stats})
}
func (m *LinearClassifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s linearState
	if err := modelio.Decode(b, "svm.linear_classifier", &s); err != nil {
		return err
	}
	w, err := s.Weights.Unpack()
	if err != nil {
		return err
	}
	if len(s.Classes) < 2 || !modelio.Classes(s.Classes) || w.Rows() != len(s.Classes) || !modelio.Vector(s.Bias, w.Rows()) || len(s.Stats) != w.Rows() {
		return learning.ErrInvalidOption
	}
	for _, v := range s.Stats {
		if v.Iterations < 0 || !check.Finite(v.GradientNorm) || v.GradientNorm < 0 {
			return learning.ErrInvalidOption
		}
	}
	*m = LinearClassifier{s.Classes, w, s.Bias, s.Stats}
	return nil
}
