package ensemble

import (
	"context"
	"encoding/json"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/data"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/learning/tree"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
	"sort"
)

// AdaBoostOptions defaults to 50 stages and learning rate 1. Tree depth
// defaults to one for SAMME classification, three for AdaBoost.R2.
type AdaBoostOptions struct {
	Stages       int
	LearningRate float64
	Seed         int64
	Tree         tree.Options
}

func adaOptions(o AdaBoostOptions, class bool) (AdaBoostOptions, error) {
	if o.Stages == 0 {
		o.Stages = 50
	}
	if o.LearningRate == 0 {
		o.LearningRate = 1
	}
	if o.Tree.MaxDepth == 0 {
		if class {
			o.Tree.MaxDepth = 1
		} else {
			o.Tree.MaxDepth = 3
		}
	}
	if o.Stages < 1 || !(o.LearningRate > 0 && o.LearningRate <= 1) {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func uniform(n int) []float64 {
	w := make([]float64, n)
	for i := range w {
		w[i] = 1 / float64(n)
	}
	return w
}
func updateWeights(w []float64, change func(int) float64) error {
	for i, v := range w {
		w[i] = math.Log(v) + change(i)
	}
	_, err := mathx.NormalizeLogs(w)
	return err
}

type AdaBoostClassifier struct {
	features int
	classes  []int
	trees    []*tree.Classifier
	weights  []float64
}

func (m *AdaBoostClassifier) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}
func (m *AdaBoostClassifier) TreeCount() int {
	if m == nil {
		return 0
	}
	return len(m.trees)
}
func (m *AdaBoostClassifier) EstimatorWeights() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.weights)
}

// FitAdaBoostClassifier implements discrete multiclass SAMME with weighted
// CART learners. Stops early after a perfect learner or when a later learner
// fails to beat chance. No valid weak learner returns ErrNoConvergence.
func FitAdaBoostClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, o AdaBoostOptions) (*AdaBoostClassifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, _, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	if len(classes) < 2 {
		return nil, learning.ErrInvalidLabel
	}
	o, err = adaOptions(o, true)
	if err != nil {
		return nil, err
	}
	w := uniform(x.Rows())
	m := &AdaBoostClassifier{features: x.Cols(), classes: classes}
	k := float64(len(classes))
	for _, seed := range seeds(o.Stages, o.Seed) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		opts := o.Tree
		opts.Seed = seed
		t, err := tree.FitWeightedClassifier(ctx, x, labels, w, opts)
		if err != nil {
			return nil, err
		}
		p, err := t.Predict(x)
		if err != nil {
			return nil, err
		}
		e := 0.
		for i, c := range p {
			if c != labels[i] {
				e += w[i]
			}
		}
		if e >= 1-1/k-1e-15 {
			break
		}
		e = max(1e-15, e)
		alpha := o.LearningRate * (math.Log1p(-e) - math.Log(e) + math.Log(k-1))
		if !check.Finite(alpha) || alpha <= 0 {
			break
		}
		m.trees = append(m.trees, t)
		m.weights = append(m.weights, alpha)
		if e <= 1e-15 {
			break
		}
		if err := updateWeights(w, func(i int) float64 {
			if p[i] != labels[i] {
				return alpha
			}
			return 0
		}); err != nil {
			return nil, err
		}
	}
	if len(m.trees) == 0 {
		return nil, learning.ErrNoConvergence
	}
	return m, nil
}

// PredictProba returns normalized SAMME vote weights in Classes order.
// These vote fractions are not calibrated posterior probabilities.
func (m *AdaBoostClassifier) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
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
	sum := 0.
	for _, v := range m.weights {
		sum += v
	}
	if !check.Finite(sum) || sum <= 0 {
		return dense.Matrix[float64]{}, learning.ErrNonFinite
	}
	for i, t := range m.trees {
		v, err := t.Predict(x)
		if err != nil {
			return dense.Matrix[float64]{}, err
		}
		w := m.weights[i] / sum
		for j, c := range v {
			col := sort.SearchInts(m.classes, c)
			out.Row(j)[col] += w
		}
	}
	return out, nil
}
func (m *AdaBoostClassifier) Predict(x dense.Matrix[float64]) ([]int, error) {
	p, err := m.PredictProba(x)
	if err != nil {
		return nil, err
	}
	out := make([]int, x.Rows())
	for i := range out {
		out[i] = m.classes[mathx.Argmax(p.Row(i))]
	}
	return out, nil
}

type AdaBoostRegressor struct {
	features int
	trees    []*tree.Regressor
	weights  []float64
}

func (m *AdaBoostRegressor) TreeCount() int {
	if m == nil {
		return 0
	}
	return len(m.trees)
}
func (m *AdaBoostRegressor) EstimatorWeights() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.weights)
}

// FitAdaBoostRegressor implements AdaBoost.R2 with weighted resampling,
// normalized absolute errors, and a weighted-median prediction.
func FitAdaBoostRegressor(ctx context.Context, x dense.Matrix[float64], y []float64, o AdaBoostOptions) (*AdaBoostRegressor, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return nil, err
	}
	o, err := adaOptions(o, false)
	if err != nil {
		return nil, err
	}
	w := uniform(len(y))
	m := &AdaBoostRegressor{features: x.Cols()}
	for _, seed := range seeds(o.Stages, o.Seed) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		idx, err := data.WeightedSample(w, len(y), seed)
		if err != nil {
			return nil, err
		}
		a, err := data.SelectRows(x, idx)
		if err != nil {
			return nil, err
		}
		b, err := data.Select(y, idx)
		if err != nil {
			return nil, err
		}
		opts := o.Tree
		opts.Seed = seed
		t, err := tree.FitRegressor(ctx, a, b, opts)
		if err != nil {
			return nil, err
		}
		p, err := t.Predict(x)
		if err != nil {
			return nil, err
		}
		mx := 0.
		for i := range p {
			p[i] = math.Abs(p[i] - y[i])
			if !check.Finite(p[i]) {
				return nil, learning.ErrNonFinite
			}
			mx = max(mx, p[i])
		}
		e := 0.
		if mx > 0 {
			for i := range p {
				p[i] /= mx
				e += w[i] * p[i]
			}
		}
		if e >= .5-1e-15 {
			break
		}
		e = max(1e-15, e)
		alpha := o.LearningRate * (math.Log1p(-e) - math.Log(e))
		if alpha <= 0 || !check.Finite(alpha) {
			break
		}
		m.trees = append(m.trees, t)
		m.weights = append(m.weights, alpha)
		if e <= 1e-15 {
			break
		}
		if err := updateWeights(w, func(i int) float64 { return -alpha * (1 - p[i]) }); err != nil {
			return nil, err
		}
	}
	if len(m.trees) == 0 {
		return nil, learning.ErrNoConvergence
	}
	return m, nil
}
func (m *AdaBoostRegressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return nil, err
	}
	v, err := dense.Zeros[float64](len(m.trees), x.Rows())
	if err != nil {
		return nil, learning.ErrDimension
	}
	sum := 0.
	for i, t := range m.trees {
		p, err := t.Predict(x)
		if err != nil {
			return nil, err
		}
		copy(v.Row(i), p)
		sum += m.weights[i]
	}
	if !check.Finite(sum) || sum <= 0 {
		return nil, learning.ErrNonFinite
	}
	idx := make([]int, len(m.trees))
	out := make([]float64, x.Rows())
	for i := range out {
		for j := range idx {
			idx[j] = j
		}
		sort.SliceStable(idx, func(a, b int) bool { return v.At(idx[a], i) < v.At(idx[b], i) })
		w := 0.
		for _, j := range idx {
			w += m.weights[j]
			out[i] = v.At(j, i)
			if w >= sum/2 {
				break
			}
		}
	}
	return out, nil
}

type adaState struct {
	Features int
	Classes  []int
	Trees    []json.RawMessage
	Weights  []float64
}

func (m *AdaBoostClassifier) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	v, err := packTrees(m.trees)
	if err != nil {
		return nil, err
	}
	return modelio.Encode("ensemble.adaboost_classifier", adaState{m.features, m.classes, v, m.weights})
}
func (m *AdaBoostClassifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s adaState
	if err := modelio.Decode(b, "ensemble.adaboost_classifier", &s); err != nil {
		return err
	}
	if s.Features < 1 || len(s.Classes) < 2 || !modelio.Classes(s.Classes) || !modelio.Positive(s.Weights, len(s.Trees)) {
		return learning.ErrInvalidOption
	}
	ts := make([]*tree.Classifier, len(s.Trees))
	for i, b := range s.Trees {
		t := new(tree.Classifier)
		if err := t.UnmarshalBinary(b); err != nil {
			return err
		}
		if t.FeatureCount() != s.Features || !slices.Equal(t.Classes(), s.Classes) {
			return learning.ErrDimension
		}
		ts[i] = t
	}
	*m = AdaBoostClassifier{s.Features, s.Classes, ts, s.Weights}
	return nil
}
func (m *AdaBoostRegressor) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	v, err := packTrees(m.trees)
	if err != nil {
		return nil, err
	}
	return modelio.Encode("ensemble.adaboost_regressor", adaState{Features: m.features, Trees: v, Weights: m.weights})
}
func (m *AdaBoostRegressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s adaState
	if err := modelio.Decode(b, "ensemble.adaboost_regressor", &s); err != nil {
		return err
	}
	if !modelio.Positive(s.Weights, len(s.Trees)) {
		return learning.ErrInvalidOption
	}
	ts, err := unpackRegressors(forestState{Features: s.Features, Classes: s.Classes, Trees: s.Trees})
	if err != nil {
		return err
	}
	*m = AdaBoostRegressor{s.Features, ts, s.Weights}
	return nil
}
