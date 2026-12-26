package ensemble

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/tree"
	"go-toolkit/ds/matrix/dense"
)

// HistogramBoostingOptions controls deterministic quantile-binned gradient
// boosting. Defaults: 100 stages, learning rate .1, 255 bins and depth 3.
// Classification defaults to clipping each Newton leaf to magnitude 5.
type HistogramBoostingOptions struct {
	Stages, MaxBins int
	LearningRate    float64
	Tree            tree.HistogramOptions
}

func histogramBoostOptions(o HistogramBoostingOptions) (HistogramBoostingOptions, error) {
	if o.Stages == 0 {
		o.Stages = 100
	}
	if o.LearningRate == 0 {
		o.LearningRate = .1
	}
	if o.MaxBins == 0 {
		o.MaxBins = 255
	}
	if o.Stages < 1 || !(o.LearningRate > 0 && o.LearningRate <= 1) || o.MaxBins < 2 || o.MaxBins > 65536 {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}

// FitHistogramGradientBoostingRegressor trains squared-loss Newton trees,
// using one binned training matrix across all stages. Prediction uses raw
// feature thresholds and the same model representation as exact boosting.
func FitHistogramGradientBoostingRegressor(ctx context.Context, x dense.Matrix[float64], y []float64, o HistogramBoostingOptions) (*GradientBoostingRegressor, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return nil, err
	}
	o, err := histogramBoostOptions(o)
	if err != nil {
		return nil, err
	}
	b, err := tree.FitBinner(ctx, x, o.MaxBins)
	if err != nil {
		return nil, err
	}
	mean, err := check.Mean(y)
	if err != nil {
		return nil, err
	}
	m := &GradientBoostingRegressor{x.Cols(), mean, o.LearningRate, make([]*tree.Regressor, 0, o.Stages)}
	logits, g, h := make([]float64, len(y)), make([]float64, len(y)), make([]float64, len(y))
	for i := range y {
		logits[i] = mean
		h[i] = 1
	}
	for s := 0; s < o.Stages; s++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for i, v := range y {
			g[i] = v - logits[i]
		}
		t, err := tree.FitHistogramNewton(ctx, b, g, h, o.Tree)
		if err != nil {
			return nil, err
		}
		v, err := t.Predict(x)
		if err != nil {
			return nil, err
		}
		for i, a := range v {
			logits[i] += o.LearningRate * a
		}
		if err := check.Values(logits); err != nil {
			return nil, err
		}
		m.trees = append(m.trees, t)
	}
	return m, nil
}

// FitHistogramGradientBoostingClassifier uses simultaneous multiclass
// negative gradients and diagonal log-loss Hessians, omitting cross-class
// Hessian terms. Each stage fits one histogram Newton tree per class.
func FitHistogramGradientBoostingClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, o HistogramBoostingOptions) (*GradientBoostingClassifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, y, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	o, err = histogramBoostOptions(o)
	if err != nil {
		return nil, err
	}
	if o.Tree.MaxLeafValue == 0 {
		o.Tree.MaxLeafValue = 5
	}
	b, err := tree.FitBinner(ctx, x, o.MaxBins)
	if err != nil {
		return nil, err
	}
	return boostClassifier(ctx, x, classes, y, o.Stages, o.LearningRate, func(ctx context.Context, s, c int, g, h []float64) (*tree.Regressor, error) {
		return tree.FitHistogramNewton(ctx, b, g, h, o.Tree)
	})
}
