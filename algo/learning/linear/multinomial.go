package linear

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

// MultinomialOptions uses mean categorical cross entropy plus L2*|W|²/2.
// Intercepts are unpenalized, features are not automatically standardized.
type MultinomialOptions struct {
	L2            float64
	NoIntercept   bool
	MaxIterations int
	Tolerance     float64
}
type MultinomialLogistic struct {
	classes []int
	weights dense.Matrix[float64]
	bias    []float64
	stats   LogisticStats
}

func (m *MultinomialLogistic) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}

// Coefficients returns one row per class in Classes order.
func (m *MultinomialLogistic) Coefficients() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.weights.Clone()
}
func (m *MultinomialLogistic) Intercepts() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.bias)
}
func (m *MultinomialLogistic) Stats() LogisticStats {
	if m == nil {
		return LogisticStats{}
	}
	return m.stats
}
func (m *MultinomialLogistic) DecisionFunction(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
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
func (m *MultinomialLogistic) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	out, err := m.DecisionFunction(x)
	if err != nil {
		return out, err
	}
	for i := 0; i < out.Rows(); i++ {
		if _, err = mathx.NormalizeLogs(out.Row(i)); err != nil {
			return dense.Matrix[float64]{}, err
		}
	}
	return out, nil
}
func (m *MultinomialLogistic) Predict(x dense.Matrix[float64]) ([]int, error) {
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

// FitMultinomialLogistic trains a native full-batch softmax classifier.
func FitMultinomialLogistic(ctx context.Context, x dense.Matrix[float64], labels []int, o MultinomialOptions) (*MultinomialLogistic, error) {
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
	if o.MaxIterations == 0 {
		o.MaxIterations = 2000
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-6
	}
	if !check.Finite(o.L2) || o.L2 < 0 || o.MaxIterations < 1 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 {
		return nil, learning.ErrInvalidOption
	}
	p, k, n := x.Cols(), len(classes), float64(x.Rows())
	width := p
	if !o.NoIntercept {
		if p == math.MaxInt {
			return nil, learning.ErrDimension
		}
		width++
	}
	if k > math.MaxInt/width {
		return nil, learning.ErrDimension
	}
	w := make([]float64, k*width)
	logits := make([]float64, k)
	if !o.NoIntercept {
		counts := make([]int, k)
		for _, c := range y {
			counts[c]++
		}
		for c, v := range counts {
			w[c*width+p] = math.Log(float64(v) / n)
		}
	}
	objective := func(w, g []float64) float64 {
		clear(g)
		value := 0.
		for i, c := range y {
			if ctx.Err() != nil {
				return math.Inf(1)
			}
			mx := -math.MaxFloat64
			for j := 0; j < k; j++ {
				off := j * width
				z := 0.
				if !o.NoIntercept {
					z = w[off+p]
				}
				for l, v := range x.Row(i) {
					z += v * w[off+l]
				}
				if !check.Finite(z) {
					return math.Inf(1)
				}
				logits[j] = z
				mx = max(mx, z)
			}
			trueZ := logits[c]
			sum := 0.
			for j, z := range logits {
				logits[j] = math.Exp(z - mx)
				sum += logits[j]
			}
			delta := mx - trueZ
			if math.IsInf(delta, 0) {
				delta = mx/n - trueZ/n
			} else {
				delta /= n
			}
			value += delta + math.Log(sum)/n
			for j, v := range logits {
				r := v / sum
				if j == c {
					r--
				}
				r /= n
				off := j * width
				for l, a := range x.Row(i) {
					g[off+l] += a * r
				}
				if !o.NoIntercept {
					g[off+p] += r
				}
			}
		}
		for c := 0; c < k; c++ {
			off := c * width
			for j := 0; j < p; j++ {
				z := w[off+j]
				value += (o.L2 * .5 * z) * z
				g[off+j] += o.L2 * z
			}
		}
		return value
	}
	st, err := mathx.MinimizeSmooth(ctx, w, o.MaxIterations, o.Tolerance, objective)
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if err != nil && err != learning.ErrNoConvergence {
		return nil, err
	}
	weights, e := dense.Zeros[float64](k, p)
	if e != nil {
		return nil, learning.ErrDimension
	}
	bias := make([]float64, k)
	for c := 0; c < k; c++ {
		copy(weights.Row(c), w[c*width:c*width+p])
		if !o.NoIntercept {
			bias[c] = w[c*width+p]
		}
	}
	m := &MultinomialLogistic{classes, weights, bias, LogisticStats{st.Iterations, st.GradientNorm, st.Converged}}
	return m, err
}

// FitMulticlassLogistic is an explicit alias for multinomial softmax fitting.
func FitMulticlassLogistic(ctx context.Context, x dense.Matrix[float64], labels []int, o MultinomialOptions) (*MultinomialLogistic, error) {
	return FitMultinomialLogistic(ctx, x, labels, o)
}

type multinomialState struct {
	Classes []int
	Weights modelio.Matrix
	Bias    []float64
	Stats   LogisticStats
}

func (m *MultinomialLogistic) MarshalBinary() ([]byte, error) {
	if m == nil || !m.weights.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("linear.multinomial_logistic", multinomialState{m.classes, modelio.Pack(m.weights), m.bias, m.stats})
}
func (m *MultinomialLogistic) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s multinomialState
	if err := modelio.Decode(b, "linear.multinomial_logistic", &s); err != nil {
		return err
	}
	w, err := s.Weights.Unpack()
	if err != nil {
		return err
	}
	if len(s.Classes) < 2 || !modelio.Classes(s.Classes) || w.Rows() != len(s.Classes) || !modelio.Vector(s.Bias, w.Rows()) || s.Stats.Iterations < 0 || !check.Finite(s.Stats.GradientNorm) || s.Stats.GradientNorm < 0 {
		return learning.ErrInvalidOption
	}
	*m = MultinomialLogistic{s.Classes, w, s.Bias, s.Stats}
	return nil
}
