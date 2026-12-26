// Package modelselection evaluates concrete fitted predictors without imposing
// an estimator interface on model families. Fit callbacks must create a fresh
// model (and fit preprocessing) for each training partition.
package modelselection

import (
	"context"
	"fmt"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/data"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
	"math"
	"math/rand"
	"slices"
	"sort"
)

type Predictor[Y any] interface {
	Predict(dense.Matrix[float64]) ([]Y, error)
}
type Scorer[Y any] func(actual, predicted []Y) (float64, error)
type Result struct {
	Scores       []float64
	Mean, StdDev float64
}

func validate[Y any](ctx context.Context, x dense.Matrix[float64], y []Y, folds []data.Fold, score Scorer[Y]) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if !x.Valid() || len(y) != x.Rows() || len(folds) == 0 {
		return learning.ErrDimension
	}
	if score == nil {
		return learning.ErrInvalidOption
	}
	for _, f := range folds {
		if len(f.Train) == 0 || len(f.Test) == 0 {
			return learning.ErrDimension
		}
		seen := make([]bool, x.Rows())
		for _, part := range [][]int{f.Train, f.Test} {
			for _, i := range part {
				if i < 0 || i >= x.Rows() || seen[i] {
					return learning.ErrDimension
				}
				seen[i] = true
			}
		}
	}
	return nil
}
func summarize(scores []float64) (Result, error) {
	mean, err := check.Mean(scores)
	if err != nil {
		return Result{}, err
	}
	var std float64
	for _, s := range scores {
		std = math.Hypot(std, (s-mean)/math.Sqrt(float64(len(scores))))
	}
	if !check.Finite(std) {
		return Result{}, learning.ErrNonFinite
	}
	return Result{slices.Clone(scores), mean, std}, nil
}

func evaluate[Y any, M Predictor[Y]](ctx context.Context, x dense.Matrix[float64], y []Y, f data.Fold, fit func(context.Context, dense.Matrix[float64], []Y) (M, error), score Scorer[Y], trainScore bool) (test, train float64, err error) {
	if err = ctx.Err(); err != nil {
		return
	}
	xt, err := data.SelectRows(x, f.Train)
	if err != nil {
		return 0, 0, err
	}
	yt, err := data.Select(y, f.Train)
	if err != nil {
		return 0, 0, err
	}
	xv, err := data.SelectRows(x, f.Test)
	if err != nil {
		return 0, 0, err
	}
	yv, err := data.Select(y, f.Test)
	if err != nil {
		return 0, 0, err
	}
	m, err := fit(ctx, xt, yt)
	if err != nil {
		return 0, 0, err
	}
	p, err := m.Predict(xv)
	if err != nil {
		return 0, 0, err
	}
	if len(p) != len(yv) {
		return 0, 0, learning.ErrDimension
	}
	test, err = score(yv, p)
	if err != nil {
		return 0, 0, err
	}
	if !check.Finite(test) {
		return 0, 0, learning.ErrNonFinite
	}
	if trainScore {
		p, err = m.Predict(xt)
		if err != nil {
			return 0, 0, err
		}
		if len(p) != len(yt) {
			return 0, 0, learning.ErrDimension
		}
		train, err = score(yt, p)
		if err != nil {
			return 0, 0, err
		}
		if !check.Finite(train) {
			return 0, 0, learning.ErrNonFinite
		}
	}
	return test, train, ctx.Err()
}

// CrossValidate evaluates each fold independently; errors identify the fold.
// The mean and population standard deviation weight every fold equally.
func CrossValidate[Y any, M Predictor[Y]](ctx context.Context, x dense.Matrix[float64], y []Y, folds []data.Fold, fit func(context.Context, dense.Matrix[float64], []Y) (M, error), score Scorer[Y]) (Result, error) {
	if err := validate(ctx, x, y, folds, score); err != nil {
		return Result{}, err
	}
	if fit == nil {
		return Result{}, learning.ErrInvalidOption
	}
	scores := make([]float64, len(folds))
	for i, f := range folds {
		s, _, err := evaluate(ctx, x, y, f, fit, score, false)
		if err != nil {
			return Result{}, fmt.Errorf("fold %d: %w", i, err)
		}
		scores[i] = s
	}
	return summarize(scores)
}

type Direction uint8

const (
	Maximize Direction = iota
	Minimize
)

type Candidate[P any] struct {
	Parameters P
	Result     Result
}
type SearchResult[P any] struct {
	Candidates []Candidate[P]
	BestIndex  int
}

// GridSearch evaluates each caller-supplied parameter combination in order.
// Equal scores favor the first candidate. The selected model is not refitted.
func GridSearch[Y any, P any, M Predictor[Y]](ctx context.Context, x dense.Matrix[float64], y []Y, folds []data.Fold, candidates []P, fit func(context.Context, dense.Matrix[float64], []Y, P) (M, error), score Scorer[Y], direction Direction) (SearchResult[P], error) {
	out := SearchResult[P]{BestIndex: -1}
	if len(candidates) == 0 || fit == nil || direction > Minimize {
		return out, learning.ErrInvalidOption
	}
	if err := validate(ctx, x, y, folds, score); err != nil {
		return out, err
	}
	for i, p := range candidates {
		r, err := CrossValidate(ctx, x, y, folds, func(c context.Context, a dense.Matrix[float64], b []Y) (M, error) { return fit(c, a, b, p) }, score)
		if err != nil {
			return out, fmt.Errorf("candidate %d: %w", i, err)
		}
		out.Candidates = append(out.Candidates, Candidate[P]{p, r})
		if out.BestIndex < 0 || (direction == Maximize && r.Mean > out.Candidates[out.BestIndex].Result.Mean) || (direction == Minimize && r.Mean < out.Candidates[out.BestIndex].Result.Mean) {
			out.BestIndex = i
		}
	}
	return out, nil
}

// RandomSearch samples distinct candidates without replacement using a seed.
func RandomSearch[Y any, P any, M Predictor[Y]](ctx context.Context, x dense.Matrix[float64], y []Y, folds []data.Fold, candidates []P, trials int, seed int64, fit func(context.Context, dense.Matrix[float64], []Y, P) (M, error), score Scorer[Y], direction Direction) (SearchResult[P], error) {
	if trials < 1 || trials > len(candidates) {
		return SearchResult[P]{BestIndex: -1}, learning.ErrInvalidOption
	}
	indices := rand.New(rand.NewSource(seed)).Perm(len(candidates))
	subset := make([]P, trials)
	for i, j := range indices[:trials] {
		subset[i] = candidates[j]
	}
	return GridSearch(ctx, x, y, folds, subset, fit, score, direction)
}

// ParameterGrid expands a Cartesian product in sorted key order. An empty
// grid represents one empty combination. Each output map is independent.
func ParameterGrid[T any](grid map[string][]T) ([]map[string]T, error) {
	keys := make([]string, 0, len(grid))
	size := 1
	for k, v := range grid {
		if len(v) == 0 || size > math.MaxInt/len(v) {
			return nil, learning.ErrDimension
		}
		size *= len(v)
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]map[string]T, 0, size)
	for i := 0; i < size; i++ {
		p := make(map[string]T, len(keys))
		q := i
		for j := len(keys) - 1; j >= 0; j-- {
			k := keys[j]
			v := grid[k]
			p[k] = v[q%len(v)]
			q /= len(v)
		}
		out = append(out, p)
	}
	return out, nil
}

type CurvePoint struct {
	TrainSize         int
	Train, Validation Result
}

// LearningCurve evaluates increasing training sizes with the same held-out
// rows. Training prefixes follow the supplied index order; callers may shuffle
// their training indices when that is appropriate for the data.
func LearningCurve[Y any, M Predictor[Y]](ctx context.Context, x dense.Matrix[float64], y []Y, folds []data.Fold, sizes []int, fit func(context.Context, dense.Matrix[float64], []Y) (M, error), score Scorer[Y]) ([]CurvePoint, error) {
	if err := validate(ctx, x, y, folds, score); err != nil {
		return nil, err
	}
	if len(sizes) == 0 || fit == nil {
		return nil, learning.ErrInvalidOption
	}
	out := make([]CurvePoint, 0, len(sizes))
	prev := 0
	for _, size := range sizes {
		if size <= prev {
			return nil, learning.ErrInvalidOption
		}
		prev = size
		for _, f := range folds {
			if size > len(f.Train) {
				return nil, learning.ErrDimension
			}
		}
		tes, trs := make([]float64, len(folds)), make([]float64, len(folds))
		for i, f := range folds {
			f.Train = f.Train[:size]
			s, t, err := evaluate(ctx, x, y, f, fit, score, true)
			if err != nil {
				return nil, fmt.Errorf("size %d fold %d: %w", size, i, err)
			}
			tes[i], trs[i] = s, t
		}
		tr, err := summarize(trs)
		if err != nil {
			return nil, err
		}
		te, err := summarize(tes)
		if err != nil {
			return nil, err
		}
		out = append(out, CurvePoint{size, tr, te})
	}
	return out, nil
}
