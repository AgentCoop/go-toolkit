package tree

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
	"math"
	"math/rand"
	"slices"
)

// FitWeightedClassifier uses nonnegative sample weights for Gini splits and
// empirical leaf probabilities. Zero-weight samples do not participate in
// splitting or leaf counts. Labels retain their sorted original class order.
func FitWeightedClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, weights []float64, o Options) (*Classifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, encoded, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	if len(weights) != x.Rows() {
		return nil, learning.ErrDimension
	}
	o, err = validate(o, x.Cols())
	if err != nil {
		return nil, err
	}
	mx := 0.
	for _, v := range weights {
		if !check.Finite(v) || v < 0 {
			return nil, learning.ErrInvalidOption
		}
		mx = max(mx, v)
	}
	if mx == 0 {
		return nil, learning.ErrInvalidOption
	}
	w := make([]float64, len(weights))
	sum := 0.
	for i, v := range weights {
		w[i] = v / mx
		sum += w[i]
	}
	for i := range w {
		w[i] /= sum
	}
	b := builder{ctx: ctx, x: x, labels: encoded, classes: len(classes), opts: o, rng: rand.New(rand.NewSource(o.Seed)), weights: w}
	t, err := b.fit()
	if err != nil {
		return nil, err
	}
	return &Classifier{t, classes}, nil
}

// FitExtraClassifier chooses one random numeric threshold per candidate
// feature at each node, then takes the best valid impurity reduction.
func FitExtraClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, o Options) (*Classifier, error) {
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
	b := builder{ctx: ctx, x: x, labels: encoded, classes: len(classes), opts: o, rng: rand.New(rand.NewSource(o.Seed)), randomSplit: true}
	t, err := b.fit()
	if err != nil {
		return nil, err
	}
	return &Classifier{t, classes}, nil
}
func FitExtraRegressor(ctx context.Context, x dense.Matrix[float64], y []float64, o Options) (*Regressor, error) {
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
	scale := 0.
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
	b := builder{ctx: ctx, x: x, y: targets, scale: scale, opts: o, rng: rand.New(rand.NewSource(o.Seed)), randomSplit: true}
	t, err := b.fit()
	if err != nil {
		return nil, err
	}
	return &Regressor{t}, nil
}
func (b *builder) weightedClassSplit(rows []int, f int) (int, float64) {
	l, r := make([]float64, b.classes), make([]float64, b.classes)
	suffixTotal, suffixClass := make([]float64, len(rows)+1), make([]float64, len(rows))
	for i := len(rows) - 1; i >= 0; i-- {
		j := rows[i]
		c, w := b.labels[j], b.weights[j]
		suffixClass[i] = r[c]
		r[c] += w
		suffixTotal[i] = suffixTotal[i+1] + w
	}
	lt, best := 0., 0.
	cut := 0
	for i := 1; i < len(rows); i++ {
		j := rows[i-1]
		c, w := b.labels[j], b.weights[j]
		l[c] += w
		r[c] = suffixClass[i-1]
		lt += w
		rt := suffixTotal[i]
		if i < b.opts.MinSamplesLeaf || len(rows)-i < b.opts.MinSamplesLeaf || b.x.At(j, f) == b.x.At(rows[i], f) || lt <= 0 || rt <= 0 {
			continue
		}
		d := 0.
		for c := range l {
			v := l[c]/lt - r[c]/rt
			d += v * v
		}
		gain := lt / (lt + rt) * rt * d
		if gain > best {
			best, cut = gain, i
		}
	}
	return cut, best
}
func (b *builder) randomBestSplit(rows []int) (feature, cut int, ordered []int, threshold float64, err error) {
	features := make([]int, b.x.Cols())
	for i := range features {
		features[i] = i
	}
	for i := 0; i < b.opts.MaxFeatures; i++ {
		j := i + b.rng.Intn(len(features)-i)
		features[i], features[j] = features[j], features[i]
	}
	features = features[:b.opts.MaxFeatures]
	slices.Sort(features)
	feature = -1
	best := 0.
	work := make([]int, len(rows))
	for _, f := range features {
		if err = b.ctx.Err(); err != nil {
			return
		}
		lo, hi := b.x.At(rows[0], f), b.x.At(rows[0], f)
		for _, i := range rows[1:] {
			v := b.x.At(i, f)
			lo = min(lo, v)
			hi = max(hi, v)
		}
		if lo == hi {
			continue
		}
		u := b.rng.Float64()
		t := (1-u)*lo + u*hi
		if t < lo || t >= hi {
			t = lo
		}
		l, r := 0, len(rows)
		for _, i := range rows {
			if b.x.At(i, f) <= t {
				work[l] = i
				l++
			} else {
				r--
				work[r] = i
			}
		}
		if l < b.opts.MinSamplesLeaf || len(rows)-l < b.opts.MinSamplesLeaf {
			continue
		}
		var gain float64
		nl, nr := float64(l), float64(len(rows)-l)
		if b.classes > 0 {
			a, c := make([]float64, b.classes), make([]float64, b.classes)
			for _, i := range work[:l] {
				a[b.labels[i]]++
			}
			for _, i := range work[l:] {
				c[b.labels[i]]++
			}
			for j, v := range a {
				d := v/nl - c[j]/nr
				gain += d * d
			}
		} else {
			a, c := 0., 0.
			for _, i := range work[:l] {
				a += b.y[i] / nl
			}
			for _, i := range work[l:] {
				c += b.y[i] / nr
			}
			d := a - c
			gain = d * d
		}
		gain *= nl / float64(len(rows)) * nr
		if gain > best && (b.classes == 0 || gain > 1e-14) {
			feature, cut, threshold, best = f, l, t, gain
			ordered = append(ordered[:0], work...)
		}
	}
	return
}
