// Package tree implements numerical CART classification and regression trees.
package tree

import (
	"context"
	"math"
	"math/rand"
	"slices"
	"sort"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/ds/matrix/dense"
)

// Options controls the greedy binary splits. Defaults: maximum depth 32
// (root depth 0), minimum split size 2, minimum leaf size 1, all features.
// MaxFeatures limits the randomly sampled candidates at each node, using Seed.
// Only positive impurity decreases above numerical roundoff are accepted.
type Options struct {
	MaxDepth        int
	MinSamplesSplit int
	MinSamplesLeaf  int
	MaxFeatures     int
	Seed            int64
}

func validate(o Options, p int) (Options, error) {
	if o.MaxDepth == 0 {
		o.MaxDepth = 32
	}
	if o.MinSamplesSplit == 0 {
		o.MinSamplesSplit = 2
	}
	if o.MinSamplesLeaf == 0 {
		o.MinSamplesLeaf = 1
	}
	if o.MaxFeatures == 0 {
		o.MaxFeatures = p
	}
	if o.MaxDepth < 1 || o.MinSamplesSplit < 2 || o.MinSamplesLeaf < 1 || o.MaxFeatures < 1 || o.MaxFeatures > p {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}

// node is a model-specific binary tree node; internal nodes route <= threshold
// left. Leaf probabilities are empirical class frequencies.
type node struct {
	feature     int // -1 for a leaf
	threshold   float64
	left, right int
	value       float64
	probs       []float64
}

type topology struct {
	features, depth int
	nodes           []node
}

func (t *topology) leaf(row []float64) node {
	i := 0
	for {
		n := t.nodes[i]
		if n.feature < 0 {
			return n
		}
		if row[n.feature] <= n.threshold {
			i = n.left
		} else {
			i = n.right
		}
	}
}

type Classifier struct {
	tree    topology
	classes []int
}

func (m *Classifier) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}
func (m *Classifier) Depth() int {
	if m == nil {
		return 0
	}
	return m.tree.depth
}
func (m *Classifier) NodeCount() int {
	if m == nil {
		return 0
	}
	return len(m.tree.nodes)
}

type Regressor struct{ tree topology }

func (m *Regressor) Depth() int {
	if m == nil {
		return 0
	}
	return m.tree.depth
}
func (m *Regressor) NodeCount() int {
	if m == nil {
		return 0
	}
	return len(m.tree.nodes)
}

// FitClassifier minimizes weighted Gini impurity. Arbitrary integer labels
// are supported, including single-class data. Inputs are never modified.
func FitClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, o Options) (*Classifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, encoded, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	o, err = validate(o, x.Cols())
	if err != nil {
		return nil, err
	}
	b := builder{ctx: ctx, x: x, labels: encoded, classes: len(classes), opts: o, rng: rand.New(rand.NewSource(o.Seed))}
	t, err := b.fit()
	if err != nil {
		return nil, err
	}
	return &Classifier{t, classes}, nil
}

// FitRegressor minimizes squared error. Targets are scaled internally to
// avoid overflow in the impurity calculation; leaves predict target means.
func FitRegressor(ctx context.Context, x dense.Matrix[float64], y []float64, o Options) (*Regressor, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return nil, err
	}
	o, err := validate(o, x.Cols())
	if err != nil {
		return nil, err
	}
	scale := 0.0
	for _, v := range y {
		scale = max(scale, math.Abs(v))
	}
	if scale == 0 {
		scale = 1
	}
	targets := make([]float64, len(y))
	for i, v := range y {
		targets[i] = v / scale
	}
	b := builder{ctx: ctx, x: x, y: targets, scale: scale, opts: o, rng: rand.New(rand.NewSource(o.Seed))}
	t, err := b.fit()
	if err != nil {
		return nil, err
	}
	return &Regressor{t}, nil
}

type builder struct {
	ctx         context.Context
	x           dense.Matrix[float64]
	labels      []int
	classes     int
	y           []float64
	scale       float64
	opts        Options
	rng         *rand.Rand
	tree        topology
	weights     []float64
	randomSplit bool
}

func (b *builder) fit() (topology, error) {
	b.tree.features = b.x.Cols()
	rows := make([]int, 0, b.x.Rows())
	for i := 0; i < b.x.Rows(); i++ {
		if b.weights == nil || b.weights[i] > 0 {
			rows = append(rows, i)
		}
	}
	_, err := b.grow(rows, 0)
	return b.tree, err
}

func (b *builder) grow(rows []int, depth int) (int, error) {
	if err := b.ctx.Err(); err != nil {
		return 0, err
	}
	b.tree.depth = max(b.tree.depth, depth)
	n := node{feature: -1}
	pure := true
	if b.classes > 0 {
		n.probs = make([]float64, b.classes)
		total := 0.0
		for _, i := range rows {
			w := 1.0
			if b.weights != nil {
				w = b.weights[i]
			}
			total += w
			n.probs[b.labels[i]] += w
			pure = pure && b.labels[i] == b.labels[rows[0]]
		}
		for i := range n.probs {
			n.probs[i] /= total
		}
	} else {
		mean := 0.0
		for j, i := range rows {
			mean += (b.y[i] - mean) / float64(j+1)
			pure = pure && b.y[i] == b.y[rows[0]]
		}
		n.value = min(1, max(-1, mean)) * b.scale
	}
	id := len(b.tree.nodes)
	b.tree.nodes = append(b.tree.nodes, n)
	if pure || depth >= b.opts.MaxDepth || len(rows) < b.opts.MinSamplesSplit || len(rows)/2 < b.opts.MinSamplesLeaf {
		return id, nil
	}
	var f, cut int
	var ordered []int
	var threshold float64
	var err error
	if b.randomSplit {
		f, cut, ordered, threshold, err = b.randomBestSplit(rows)
	} else {
		f, cut, ordered, err = b.bestSplit(rows)
		if err == nil && f >= 0 {
			a, c := b.x.At(ordered[cut-1], f), b.x.At(ordered[cut], f)
			threshold = a/2 + c/2
			if threshold < a || threshold >= c {
				threshold = a
			}
		}
	}
	if err != nil {
		return 0, err
	}
	if f < 0 {
		return id, nil
	}
	left, err := b.grow(ordered[:cut], depth+1)
	if err != nil {
		return 0, err
	}
	right, err := b.grow(ordered[cut:], depth+1)
	if err != nil {
		return 0, err
	}
	b.tree.nodes[id] = node{feature: f, threshold: threshold, left: left, right: right}
	return id, nil
}

func (b *builder) bestSplit(rows []int) (feature, cut int, ordered []int, err error) {
	features := make([]int, b.x.Cols())
	for i := range features {
		features[i] = i
	}
	if b.opts.MaxFeatures < len(features) {
		for i := 0; i < b.opts.MaxFeatures; i++ {
			j := i + b.rng.Intn(len(features)-i)
			features[i], features[j] = features[j], features[i]
		}
		features = features[:b.opts.MaxFeatures]
		slices.Sort(features)
	}
	feature = -1
	var best float64
	work := slices.Clone(rows)
	for _, f := range features {
		if err = b.ctx.Err(); err != nil {
			return
		}
		sort.Slice(work, func(i, j int) bool {
			a, c := b.x.At(work[i], f), b.x.At(work[j], f)
			return a < c || a == c && work[i] < work[j]
		})
		if b.x.At(work[0], f) == b.x.At(work[len(work)-1], f) {
			continue
		}
		var at int
		var gain float64
		if b.classes > 0 {
			if b.weights != nil {
				at, gain = b.weightedClassSplit(work, f)
			} else {
				at, gain = b.classSplit(work, f)
			}
		} else {
			at, gain = b.regressionSplit(work, f)
		}
		if gain > best {
			best, feature, cut = gain, f, at
			ordered = append(ordered[:0], work...)
		}
	}
	return
}

// The Gini reduction is the between-group squared distance between class
// proportions, multiplied by nLeft*nRight/n. Incremental counts make each
// candidate O(1), without evaluating every class at every threshold.
func (b *builder) classSplit(rows []int, f int) (int, float64) {
	l, r := make([]int, b.classes), make([]int, b.classes)
	for _, i := range rows {
		r[b.labels[i]]++
	}
	var ls, rs, cross float64
	for _, v := range r {
		rs += float64(v) * float64(v)
	}
	best, cut := 0.0, 0
	n := len(rows)
	for i := 1; i < n; i++ {
		c := b.labels[rows[i-1]]
		ls += 2*float64(l[c]) + 1
		rs -= 2*float64(r[c]) - 1
		cross += float64(r[c] - l[c] - 1)
		l[c]++
		r[c]--
		if i < b.opts.MinSamplesLeaf || n-i < b.opts.MinSamplesLeaf || b.x.At(rows[i-1], f) == b.x.At(rows[i], f) {
			continue
		}
		a, z := float64(i), float64(n-i)
		gain := (ls/a*z + rs/z*a - 2*cross) / float64(n)
		// Suppress roundoff-only impurity improvements on identical proportions.
		if gain > best && gain > 1e-14 {
			best, cut = gain, i
		}
	}
	return cut, best
}

func (b *builder) regressionSplit(rows []int, f int) (int, float64) {
	n := len(rows)
	right := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		right[i] = b.y[rows[i]]
		if i < n-1 {
			right[i] = right[i+1] + (right[i]-right[i+1])/float64(n-i)
		}
	}
	var mean, best float64
	cut := 0
	for i := 1; i < n; i++ {
		mean += (b.y[rows[i-1]] - mean) / float64(i)
		if i < b.opts.MinSamplesLeaf || n-i < b.opts.MinSamplesLeaf || b.x.At(rows[i-1], f) == b.x.At(rows[i], f) {
			continue
		}
		d := mean - right[i]
		gain := float64(i) / float64(n) * float64(n-i) * d * d
		if gain > best {
			best, cut = gain, i
		}
	}
	return cut, best
}

// PredictProba returns empirical frequencies at the reached leaf, in Classes order.
func (m *Classifier) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.tree.features); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.classes))
	if err != nil {
		return out, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		copy(out.Row(i), m.tree.leaf(x.Row(i)).probs)
	}
	return out, nil
}
func (m *Classifier) Predict(x dense.Matrix[float64]) ([]int, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.tree.features); err != nil {
		return nil, err
	}
	out := make([]int, x.Rows())
	for i := range out {
		out[i] = m.classes[mathx.Argmax(m.tree.leaf(x.Row(i)).probs)]
	}
	return out, nil
}
func (m *Regressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.tree.features); err != nil {
		return nil, err
	}
	out := make([]float64, x.Rows())
	for i := range out {
		out[i] = m.tree.leaf(x.Row(i)).value
	}
	return out, nil
}
