package ensemble

import (
	"context"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/tree"
	"go-toolkit/ds/matrix/dense"
)

// BoostingOptions configures squared-error gradient boosting. Defaults:
// 100 stages, learning rate 0.1, maximum tree depth 3. Rate must be in (0,1].
// Tree.Seed is replaced by a deterministic seed for each stage.
type BoostingOptions struct {
	Stages       int
	LearningRate float64
	Seed         int64
	Tree         tree.Options
}

type GradientBoostingRegressor struct {
	features      int
	initial, rate float64
	trees         []*tree.Regressor
}

func (m *GradientBoostingRegressor) TreeCount() int {
	if m == nil {
		return 0
	}
	return len(m.trees)
}

// FitGradientBoostingRegressor starts at the target mean and successively
// fits trees to residuals, shrinking each update by the learning rate.
// Stages are sequential because each stage depends on preceding predictions.
func FitGradientBoostingRegressor(ctx context.Context, x dense.Matrix[float64], y []float64, o BoostingOptions) (*GradientBoostingRegressor, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return nil, err
	}
	if o.Stages == 0 {
		o.Stages = 100
	}
	if o.LearningRate == 0 {
		o.LearningRate = 0.1
	}
	if o.Tree.MaxDepth == 0 {
		o.Tree.MaxDepth = 3
	}
	if o.Stages < 1 || !(o.LearningRate > 0 && o.LearningRate <= 1) {
		return nil, learning.ErrInvalidOption
	}
	mean, err := check.Mean(y)
	if err != nil {
		return nil, err
	}
	m := &GradientBoostingRegressor{x.Cols(), mean, o.LearningRate, make([]*tree.Regressor, 0, o.Stages)}
	predictions := make([]float64, len(y))
	for i := range predictions {
		predictions[i] = mean
	}
	residuals := make([]float64, len(y))
	for _, seed := range seeds(o.Stages, o.Seed) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for i, v := range y {
			residuals[i] = v - predictions[i]
		}
		opts := o.Tree
		opts.Seed = seed
		t, err := tree.FitRegressor(ctx, x, residuals, opts)
		if err != nil {
			return nil, err
		}
		p, err := t.Predict(x)
		if err != nil {
			return nil, err
		}
		for i, v := range p {
			predictions[i] += m.rate * v
		}
		if err := check.Values(predictions); err != nil {
			return nil, err
		}
		m.trees = append(m.trees, t)
	}
	return m, nil
}
func (m *GradientBoostingRegressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return nil, err
	}
	out := make([]float64, x.Rows())
	for i := range out {
		out[i] = m.initial
	}
	for _, t := range m.trees {
		p, err := t.Predict(x)
		if err != nil {
			return nil, err
		}
		for i, v := range p {
			out[i] += m.rate * v
		}
	}
	if err := check.Values(out); err != nil {
		return nil, err
	}
	return out, nil
}
