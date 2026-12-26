package ensemble

import (
	"context"
	"encoding/json"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/learning/tree"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
)

// GradientBoostingClassifier stores one regression tree per class per stage.
// Both exact and histogram training produce the same detached inference form.
type GradientBoostingClassifier struct {
	features int
	classes  []int
	initial  []float64
	rate     float64
	trees    []*tree.Regressor
}

func (m *GradientBoostingClassifier) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}
func (m *GradientBoostingClassifier) TreeCount() int {
	if m == nil {
		return 0
	}
	return len(m.trees)
}
func (m *GradientBoostingClassifier) Stages() int {
	if m == nil || len(m.classes) == 0 {
		return 0
	}
	return len(m.trees) / len(m.classes)
}
func (m *GradientBoostingClassifier) DecisionFunction(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || len(m.trees) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.classes))
	if err != nil {
		return out, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		copy(out.Row(i), m.initial)
	}
	for j, t := range m.trees {
		p, err := t.Predict(x)
		if err != nil {
			return dense.Matrix[float64]{}, err
		}
		c := j % len(m.classes)
		for i, v := range p {
			out.Row(i)[c] += m.rate * v
		}
	}
	if err := check.Values(out.Data()); err != nil {
		return dense.Matrix[float64]{}, err
	}
	return out, nil
}
func (m *GradientBoostingClassifier) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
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
func (m *GradientBoostingClassifier) Predict(x dense.Matrix[float64]) ([]int, error) {
	p, err := m.DecisionFunction(x)
	if err != nil {
		return nil, err
	}
	out := make([]int, x.Rows())
	for i := range out {
		out[i] = m.classes[mathx.Argmax(p.Row(i))]
	}
	return out, nil
}

type classifierTreeFit func(ctx context.Context, stage, class int, gradient, hessian []float64) (*tree.Regressor, error)

func boostClassifier(ctx context.Context, x dense.Matrix[float64], classes, y []int, stages int, rate float64, fit classifierTreeFit) (*GradientBoostingClassifier, error) {
	k, n := len(classes), x.Rows()
	if k < 2 {
		return nil, learning.ErrInvalidLabel
	}
	if stages < 1 || stages > math.MaxInt/k || !(rate > 0 && rate <= 1) {
		return nil, learning.ErrInvalidOption
	}
	prior := make([]float64, k)
	for _, c := range y {
		prior[c]++
	}
	for i, v := range prior {
		prior[i] = math.Log(v / float64(n))
	}
	m := &GradientBoostingClassifier{x.Cols(), slices.Clone(classes), prior, rate, make([]*tree.Regressor, 0, stages*k)}
	logits, err := dense.Zeros[float64](n, k)
	if err != nil {
		return nil, learning.ErrDimension
	}
	proba, err := dense.Zeros[float64](n, k)
	if err != nil {
		return nil, learning.ErrDimension
	}
	for i := 0; i < n; i++ {
		copy(logits.Row(i), prior)
	}
	grad, hess := make([]float64, n), make([]float64, n)
	for s := 0; s < stages; s++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		copy(proba.Data(), logits.Data())
		for i := 0; i < n; i++ {
			if _, err := mathx.NormalizeLogs(proba.Row(i)); err != nil {
				return nil, err
			}
		}
		// Fit every class to the same pre-stage probabilities (simultaneous update).
		for c := 0; c < k; c++ {
			for i, l := range y {
				p := proba.At(i, c)
				grad[i] = -p
				if l == c {
					grad[i]++
				}
				hess[i] = max(1e-12, p*(1-p))
			}
			t, err := fit(ctx, s, c, grad, hess)
			if err != nil {
				return nil, err
			}
			v, err := t.Predict(x)
			if err != nil {
				return nil, err
			}
			for i, a := range v {
				logits.Row(i)[c] += rate * a
			}
			m.trees = append(m.trees, t)
		}
		if err := check.Values(logits.Data()); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// FitGradientBoostingClassifier minimizes multinomial log loss using
// stage-wise exact CART fits to the negative gradient (one tree per class).
func FitGradientBoostingClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, o BoostingOptions) (*GradientBoostingClassifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, y, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	if o.Stages == 0 {
		o.Stages = 100
	}
	if o.LearningRate == 0 {
		o.LearningRate = .1
	}
	if o.Tree.MaxDepth == 0 {
		o.Tree.MaxDepth = 3
	}
	if o.Stages < 1 || o.Stages > math.MaxInt/len(classes) || !(o.LearningRate > 0 && o.LearningRate <= 1) {
		return nil, learning.ErrInvalidOption
	}
	ss := seeds(o.Stages*len(classes), o.Seed)
	return boostClassifier(ctx, x, classes, y, o.Stages, o.LearningRate, func(ctx context.Context, s, c int, g, h []float64) (*tree.Regressor, error) {
		opts := o.Tree
		opts.Seed = ss[s*len(classes)+c]
		return tree.FitRegressor(ctx, x, g, opts)
	})
}

type gradientClassifierState struct {
	Features int
	Classes  []int
	Initial  []float64
	Rate     float64
	Trees    []json.RawMessage
}

func (m *GradientBoostingClassifier) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	v, err := packTrees(m.trees)
	if err != nil {
		return nil, err
	}
	return modelio.Encode("ensemble.gradient_boosting_classifier", gradientClassifierState{m.features, m.classes, m.initial, m.rate, v})
}
func (m *GradientBoostingClassifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s gradientClassifierState
	if err := modelio.Decode(b, "ensemble.gradient_boosting_classifier", &s); err != nil {
		return err
	}
	if len(s.Classes) < 2 || !modelio.Classes(s.Classes) || !modelio.Vector(s.Initial, len(s.Classes)) || len(s.Trees)%len(s.Classes) != 0 || !(s.Rate > 0 && s.Rate <= 1) {
		return learning.ErrInvalidOption
	}
	ts, err := unpackRegressors(forestState{Features: s.Features, Trees: s.Trees})
	if err != nil {
		return err
	}
	*m = GradientBoostingClassifier{s.Features, s.Classes, s.Initial, s.Rate, ts}
	return nil
}
