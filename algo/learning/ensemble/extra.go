package ensemble

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/data"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/tree"
	"go-toolkit/ds/matrix/dense"
	"math/rand"
	"sort"
)

// ExtraTreesOptions trains randomized split trees. By default each tree sees
// the complete dataset (no bootstrap); an explicit SampleSize without
// Bootstrap samples distinct rows. Workers do not affect seeded results.
type ExtraTreesOptions struct {
	Trees, SampleSize, Workers int
	Seed                       int64
	Bootstrap                  bool
	Tree                       tree.Options
}

func extraOptions(o ExtraTreesOptions, n, p int, class bool) (ForestOptions, error) {
	v, err := forestOptions(ForestOptions{Trees: o.Trees, SampleSize: o.SampleSize, Workers: o.Workers, Seed: o.Seed, Tree: o.Tree}, n, p, class)
	if err != nil {
		return v, err
	}
	if !o.Bootstrap && v.SampleSize > n {
		return v, learning.ErrInvalidOption
	}
	return v, nil
}
func extraSample(seed int64, n, size int, bootstrapEnabled bool, o tree.Options) ([]int, tree.Options) {
	if bootstrapEnabled {
		return bootstrap(seed, n, size, o)
	}
	rng := rand.New(rand.NewSource(seed))
	o.Seed = rng.Int63()
	if size == n {
		return nil, o
	}
	return rng.Perm(n)[:size], o
}
func FitExtraTreesClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, o ExtraTreesOptions) (*ForestClassifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, _, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	v, err := extraOptions(o, x.Rows(), x.Cols(), true)
	if err != nil {
		return nil, err
	}
	m := &ForestClassifier{x.Cols(), classes, make([]*tree.Classifier, v.Trees), make([][]int, v.Trees)}
	ss := seeds(v.Trees, v.Seed)
	err = parallel(ctx, v.Trees, v.Workers, func(ctx context.Context, i int) error {
		idx, opts := extraSample(ss[i], x.Rows(), v.SampleSize, o.Bootstrap, v.Tree)
		a, y := x, labels
		if idx != nil {
			var err error
			a, err = data.SelectRows(x, idx)
			if err != nil {
				return err
			}
			y, err = data.Select(labels, idx)
			if err != nil {
				return err
			}
		}
		t, err := tree.FitExtraClassifier(ctx, a, y, opts)
		if err != nil {
			return err
		}
		cols := t.Classes()
		for j, c := range cols {
			cols[j] = sort.SearchInts(classes, c)
		}
		m.trees[i], m.columns[i] = t, cols
		return nil
	})
	if err != nil {
		return nil, err
	}
	return m, nil
}
func FitExtraTreesRegressor(ctx context.Context, x dense.Matrix[float64], y []float64, o ExtraTreesOptions) (*ForestRegressor, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return nil, err
	}
	v, err := extraOptions(o, x.Rows(), x.Cols(), false)
	if err != nil {
		return nil, err
	}
	m := &ForestRegressor{x.Cols(), make([]*tree.Regressor, v.Trees)}
	ss := seeds(v.Trees, v.Seed)
	err = parallel(ctx, v.Trees, v.Workers, func(ctx context.Context, i int) error {
		idx, opts := extraSample(ss[i], x.Rows(), v.SampleSize, o.Bootstrap, v.Tree)
		a, b := x, y
		if idx != nil {
			var err error
			a, err = data.SelectRows(x, idx)
			if err != nil {
				return err
			}
			b, err = data.Select(y, idx)
			if err != nil {
				return err
			}
		}
		t, err := tree.FitExtraRegressor(ctx, a, b, opts)
		if err != nil {
			return err
		}
		m.trees[i] = t
		return nil
	})
	if err != nil {
		return nil, err
	}
	return m, nil
}
