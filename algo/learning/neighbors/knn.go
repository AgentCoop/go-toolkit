// Package neighbors implements instance-based learning with exact search.
package neighbors

import (
	"context"
	"slices"
	"sort"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/ds/heap"
	"go-toolkit/ds/matrix/dense"
)

type Metric uint8

const (
	Euclidean Metric = iota
	Manhattan
)

type Weight uint8

const (
	Uniform Weight = iota
	InverseDistance
)

// Options uses a default K of min(5, training rows). Zero metric and weight
// select Euclidean distance and uniform voting. Equal distances favor the
// smaller original training row index.
type Options struct {
	K      int
	Metric Metric
	Weight Weight
}

type Neighbor struct {
	Index    int
	Distance float64
}

// Index owns training data and performs brute-force exact searches. Top-K
// queries retain only K candidates in a bounded heap: O(n*d+n*log K).
type Index struct {
	x      dense.Matrix[float64]
	metric Metric
}

func FitIndex(ctx context.Context, x dense.Matrix[float64], metric Metric) (*Index, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	if metric > Manhattan {
		return nil, learning.ErrInvalidOption
	}
	return &Index{x.Clone(), metric}, nil
}

func before(a, b Neighbor) bool {
	return a.Distance < b.Distance || a.Distance == b.Distance && a.Index < b.Index
}

func (m *Index) nearest(row []float64, k int) ([]Neighbor, error) {
	h := heap.New(func(a, b Neighbor) bool { return before(b, a) })
	for i := 0; i < m.x.Rows(); i++ {
		d := mathx.Distance(row, m.x.Row(i), m.metric == Manhattan)
		if !check.Finite(d) {
			return nil, learning.ErrNonFinite
		}
		v := Neighbor{i, d}
		if h.Size() < k {
			h.Insert(v)
		} else if worst, _ := h.Peek(); before(v, worst) {
			h.Extract()
			h.Insert(v)
		}
	}
	out := make([]Neighbor, k)
	for i := k - 1; i >= 0; i-- {
		out[i], _ = h.Extract()
	}
	return out, nil
}

// KNeighbors returns K neighbors for each query row in ascending distance order.
func (m *Index) KNeighbors(x dense.Matrix[float64], k int) ([][]Neighbor, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.x.Cols()); err != nil {
		return nil, err
	}
	if k < 1 || k > m.x.Rows() {
		return nil, learning.ErrInvalidOption
	}
	out := make([][]Neighbor, x.Rows())
	for i := range out {
		n, err := m.nearest(x.Row(i), k)
		if err != nil {
			return nil, err
		}
		out[i] = n
	}
	return out, nil
}

// RadiusNeighbors returns every point at distance <= radius. A query may
// have no neighbors. Radius zero matches exact duplicates.
func (m *Index) RadiusNeighbors(x dense.Matrix[float64], radius float64) ([][]Neighbor, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.x.Cols()); err != nil {
		return nil, err
	}
	if !check.Finite(radius) || radius < 0 {
		return nil, learning.ErrInvalidOption
	}
	out := make([][]Neighbor, x.Rows())
	for i := range out {
		for j := 0; j < m.x.Rows(); j++ {
			d := mathx.Distance(x.Row(i), m.x.Row(j), m.metric == Manhattan)
			if !check.Finite(d) {
				return nil, learning.ErrNonFinite
			}
			if d <= radius {
				out[i] = append(out[i], Neighbor{j, d})
			}
		}
		sort.Slice(out[i], func(a, b int) bool { return before(out[i][a], out[i][b]) })
	}
	return out, nil
}

func validate(opts Options, n int) (Options, error) {
	if opts.K == 0 {
		opts.K = min(5, n)
	}
	if opts.K < 1 || opts.K > n || opts.Metric > Manhattan || opts.Weight > InverseDistance {
		return opts, learning.ErrInvalidOption
	}
	return opts, nil
}

// weights normalizes inverse distances by the smallest distance, avoiding
// reciprocal overflow. If any distance is zero, only exact matches vote.
func weights(n []Neighbor, mode Weight) []float64 {
	w := make([]float64, len(n))
	var sum float64
	for i, v := range n {
		switch {
		case mode == Uniform:
			w[i] = 1
		case n[0].Distance == 0:
			if v.Distance == 0 {
				w[i] = 1
			}
		default:
			w[i] = n[0].Distance / v.Distance
		}
		sum += w[i]
	}
	for i := range w {
		w[i] /= sum
	}
	return w
}

// Classifier is an immutable K-nearest-neighbor classifier.
type Classifier struct {
	index           *Index
	classes, labels []int
	opts            Options
}

func FitClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, opts Options) (*Classifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, encoded, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	opts, err = validate(opts, x.Rows())
	if err != nil {
		return nil, err
	}
	return &Classifier{&Index{x.Clone(), opts.Metric}, classes, encoded, opts}, nil
}
func (m *Classifier) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}

// PredictProba returns rows of normalized votes in sorted Classes order.
func (m *Classifier) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || m.index == nil {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.index.x.Cols()); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.classes))
	if err != nil {
		return out, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		n, err := m.index.nearest(x.Row(i), m.opts.K)
		if err != nil {
			return dense.Matrix[float64]{}, err
		}
		for j, w := range weights(n, m.opts.Weight) {
			out.Row(i)[m.labels[n[j].Index]] += w
		}
	}
	return out, nil
}

// Predict chooses the smallest label on an equal vote.
func (m *Classifier) Predict(x dense.Matrix[float64]) ([]int, error) {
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

type Regressor struct {
	index *Index
	y     []float64
	opts  Options
}

func FitRegressor(ctx context.Context, x dense.Matrix[float64], y []float64, opts Options) (*Regressor, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return nil, err
	}
	opts, err := validate(opts, x.Rows())
	if err != nil {
		return nil, err
	}
	return &Regressor{&Index{x.Clone(), opts.Metric}, slices.Clone(y), opts}, nil
}

// Predict returns the weighted mean of the K neighbors' targets.
func (m *Regressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil || m.index == nil {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.index.x.Cols()); err != nil {
		return nil, err
	}
	out := make([]float64, x.Rows())
	for i := range out {
		n, err := m.index.nearest(x.Row(i), m.opts.K)
		if err != nil {
			return nil, err
		}
		for j, w := range weights(n, m.opts.Weight) {
			out[i] += w * m.y[n[j].Index]
		}
	}
	if err := check.Values(out); err != nil {
		return nil, err
	}
	return out, nil
}
