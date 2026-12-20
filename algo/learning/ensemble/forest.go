// Package ensemble implements ensembles built from classical learning models.
package ensemble

import (
	"context"
	"math"
	"math/rand"
	"runtime"
	"slices"
	"sort"
	"sync"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/data"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/tree"
	"go-toolkit/ds/matrix/dense"
)

// ForestOptions controls bootstrap sampling and per-node random feature
// selection. Zero Trees/SampleSize/Workers select 32/n/GOMAXPROCS.
// A zero Tree.MaxFeatures uses sqrt(p) for classification and p/3 for
// regression (at least 1). Set it to p for conventional bagging.
// Seeds and result ordering are independent of worker count.
type ForestOptions struct {
	Trees      int
	SampleSize int
	Workers    int
	Seed       int64
	Tree       tree.Options
}

func forestOptions(o ForestOptions, n, p int, classification bool) (ForestOptions, error) {
	if o.Trees == 0 {
		o.Trees = 32
	}
	if o.SampleSize == 0 {
		o.SampleSize = n
	}
	if o.Workers == 0 {
		o.Workers = runtime.GOMAXPROCS(0)
	}
	if o.Tree.MaxFeatures == 0 {
		o.Tree.MaxFeatures = max(1, p/3)
		if classification {
			o.Tree.MaxFeatures = max(1, int(math.Sqrt(float64(p))))
		}
	}
	if o.Trees < 1 || o.SampleSize < 1 || o.Workers < 1 || o.Tree.MaxFeatures < 1 || o.Tree.MaxFeatures > p || o.SampleSize > math.MaxInt/p {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}

func seeds(n int, seed int64) []int64 {
	r := rand.New(rand.NewSource(seed))
	out := make([]int64, n)
	for i := range out {
		out[i] = r.Int63()
	}
	return out
}

func bootstrap(seed int64, n, size int, o tree.Options) ([]int, tree.Options) {
	rng := rand.New(rand.NewSource(seed))
	idx := make([]int, size)
	for i := range idx {
		idx[i] = rng.Intn(n)
	}
	o.Seed = rng.Int63()
	return idx, o
}

// parallel fits independent models; the first failure cancels all remaining
// work, and all workers join before returning. Each job owns its output slot.
func parallel(ctx context.Context, n, workers int, job func(context.Context, int) error) error {
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	jobs := make(chan int)
	var wg sync.WaitGroup
	var once sync.Once
	var first error
	for w := 0; w < min(n, workers); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				if child.Err() != nil {
					return
				}
				if err := job(child, i); err != nil {
					once.Do(func() { first = err; cancel() })
					return
				}
			}
		}()
	}
send:
	for i := 0; i < n; i++ {
		select {
		case jobs <- i:
		case <-child.Done():
			break send
		}
	}
	close(jobs)
	wg.Wait()
	if first != nil {
		return first
	}
	return ctx.Err()
}

type ForestClassifier struct {
	features int
	classes  []int
	trees    []*tree.Classifier
	// Each bootstrap sample may omit classes; map local columns to global ones.
	columns [][]int
}

func (m *ForestClassifier) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}
func (m *ForestClassifier) TreeCount() int {
	if m == nil {
		return 0
	}
	return len(m.trees)
}

// FitForestClassifier trains independent CART classifiers on seeded bootstrap
// samples. Predictions average leaf probabilities, not hard class votes.
func FitForestClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, o ForestOptions) (*ForestClassifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, _, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	o, err = forestOptions(o, x.Rows(), x.Cols(), true)
	if err != nil {
		return nil, err
	}
	m := &ForestClassifier{x.Cols(), classes, make([]*tree.Classifier, o.Trees), make([][]int, o.Trees)}
	ss := seeds(o.Trees, o.Seed)
	err = parallel(ctx, o.Trees, o.Workers, func(ctx context.Context, i int) error {
		idx, opts := bootstrap(ss[i], x.Rows(), o.SampleSize, o.Tree)
		bx, err := data.SelectRows(x, idx)
		if err != nil {
			return err
		}
		by, err := data.Select(labels, idx)
		if err != nil {
			return err
		}
		t, err := tree.FitClassifier(ctx, bx, by, opts)
		if err != nil {
			return err
		}
		columns := t.Classes()
		for j, c := range columns {
			columns[j] = sort.SearchInts(classes, c)
		}
		m.trees[i], m.columns[i] = t, columns
		return nil
	})
	if err != nil {
		return nil, err
	}
	return m, nil
}

func (m *ForestClassifier) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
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
	for k, t := range m.trees {
		p, err := t.PredictProba(x)
		if err != nil {
			return dense.Matrix[float64]{}, err
		}
		for i := 0; i < x.Rows(); i++ {
			for j, v := range p.Row(i) {
				out.Row(i)[m.columns[k][j]] += v / float64(len(m.trees))
			}
		}
	}
	return out, nil
}
func (m *ForestClassifier) Predict(x dense.Matrix[float64]) ([]int, error) {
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

type ForestRegressor struct {
	features int
	trees    []*tree.Regressor
}

func (m *ForestRegressor) TreeCount() int {
	if m == nil {
		return 0
	}
	return len(m.trees)
}

func FitForestRegressor(ctx context.Context, x dense.Matrix[float64], y []float64, o ForestOptions) (*ForestRegressor, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return nil, err
	}
	o, err := forestOptions(o, x.Rows(), x.Cols(), false)
	if err != nil {
		return nil, err
	}
	m := &ForestRegressor{x.Cols(), make([]*tree.Regressor, o.Trees)}
	ss := seeds(o.Trees, o.Seed)
	err = parallel(ctx, o.Trees, o.Workers, func(ctx context.Context, i int) error {
		idx, opts := bootstrap(ss[i], x.Rows(), o.SampleSize, o.Tree)
		bx, err := data.SelectRows(x, idx)
		if err != nil {
			return err
		}
		by, err := data.Select(y, idx)
		if err != nil {
			return err
		}
		t, err := tree.FitRegressor(ctx, bx, by, opts)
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

func (m *ForestRegressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return nil, err
	}
	out := make([]float64, x.Rows())
	for _, t := range m.trees {
		p, err := t.Predict(x)
		if err != nil {
			return nil, err
		}
		for i, v := range p {
			out[i] += v / float64(len(m.trees))
		}
	}
	if err := check.Values(out); err != nil {
		return nil, err
	}
	return out, nil
}
