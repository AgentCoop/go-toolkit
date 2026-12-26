package tree

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
	"math"
	"sort"
)

// Binned stores an immutable quantile-binned training matrix. Cut points are
// observed finite values; codes route exactly as value <= corresponding cut.
// It can be reused across boosting stages without sorting features again.
type Binned struct {
	codes dense.Matrix[uint16]
	cuts  [][]float64
}

func (m *Binned) Rows() int {
	if m == nil {
		return 0
	}
	return m.codes.Rows()
}
func (m *Binned) Cols() int {
	if m == nil {
		return 0
	}
	return m.codes.Cols()
}
func (m *Binned) BinCount(feature int) int {
	if m == nil || feature < 0 || feature >= len(m.cuts) {
		return 0
	}
	return len(m.cuts[feature]) + 1
}

// FitBinner chooses at most maxBins (2..65536) bins per feature.
// Zero defaults to 255. Small cardinality features retain every distinct cut.
func FitBinner(ctx context.Context, x dense.Matrix[float64], maxBins int) (*Binned, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	if maxBins == 0 {
		maxBins = 255
	}
	if maxBins < 2 || maxBins > 65536 {
		return nil, learning.ErrInvalidOption
	}
	n, p := x.Rows(), x.Cols()
	codes, err := dense.Zeros[uint16](n, p)
	if err != nil {
		return nil, learning.ErrDimension
	}
	m := &Binned{codes, make([][]float64, p)}
	col := make([]float64, n)
	for j := 0; j < p; j++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for i := range col {
			col[i] = x.At(i, j)
		}
		sort.Float64s(col)
		distinct := 1
		for i := 1; i < n; i++ {
			if col[i] != col[i-1] {
				distinct++
			}
		}
		var cuts []float64
		if distinct <= maxBins {
			for i := 1; i < n; i++ {
				if col[i] != col[i-1] {
					cuts = append(cuts, col[i-1])
				}
			}
		} else {
			for k := 1; k < maxBins; k++ {
				i := min(n-1, max(0, int(float64(k)*float64(n)/float64(maxBins))-1))
				v := col[i]
				if v == col[n-1] {
					v = col[sort.SearchFloat64s(col, col[n-1])-1]
				}
				if v < col[n-1] && (len(cuts) == 0 || v > cuts[len(cuts)-1]) {
					cuts = append(cuts, v)
				}
			}
		}
		m.cuts[j] = cuts
		for i := 0; i < n; i++ {
			codes.Set(i, j, uint16(sort.SearchFloat64s(cuts, x.At(i, j))))
		}
	}
	return m, nil
}

// HistogramOptions controls a second-order histogram regression tree.
// Gradients are negative loss gradients, Hessians are positive. Leaf values
// are sum(grad)/(sum(hess)+L2); MaxLeafValue=0 disables clipping.
type HistogramOptions struct {
	MaxDepth, MinSamplesSplit, MinSamplesLeaf int
	L2, MinGain, MaxLeafValue                 float64
}

func histogramOptions(o HistogramOptions) (HistogramOptions, error) {
	if o.MaxDepth == 0 {
		o.MaxDepth = 3
	}
	if o.MinSamplesSplit == 0 {
		o.MinSamplesSplit = 2
	}
	if o.MinSamplesLeaf == 0 {
		o.MinSamplesLeaf = 1
	}
	if o.MaxDepth < 1 || o.MinSamplesSplit < 2 || o.MinSamplesLeaf < 1 || !check.Finite(o.L2) || o.L2 < 0 || !check.Finite(o.MinGain) || o.MinGain < 0 || !check.Finite(o.MaxLeafValue) || o.MaxLeafValue < 0 {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}

type moment struct {
	n    int
	g, h float64
}

func (a moment) plus(b moment) moment { return moment{a.n + b.n, a.g + b.g, a.h + b.h} }
func score(a moment, l2 float64) float64 {
	if a.n == 0 {
		return 0
	}
	return (a.g / (a.h + l2)) * a.g
}

type histBuilder struct {
	ctx               context.Context
	b                 *Binned
	gradient, hessian []float64
	opts              HistogramOptions
	tree              topology
}

// FitHistogramNewton uses per-node histograms of gradients and Hessians to
// find split gains, rather than per-node feature sorting. Its detached
// Regressor predicts on original (unbinned) feature values.
func FitHistogramNewton(ctx context.Context, b *Binned, gradient, hessian []float64, o HistogramOptions) (*Regressor, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if b == nil || !b.codes.Valid() || len(gradient) != b.Rows() || len(hessian) != b.Rows() {
		return nil, learning.ErrDimension
	}
	if err := check.Pair(gradient, hessian); err != nil {
		return nil, err
	}
	for _, h := range hessian {
		if h <= 0 {
			return nil, learning.ErrInvalidOption
		}
	}
	o, err := histogramOptions(o)
	if err != nil {
		return nil, err
	}
	builder := histBuilder{ctx: ctx, b: b, gradient: gradient, hessian: hessian, opts: o, tree: topology{features: b.Cols()}}
	rows := make([]int, b.Rows())
	for i := range rows {
		rows[i] = i
	}
	if _, err = builder.grow(rows, 0); err != nil {
		return nil, err
	}
	return &Regressor{builder.tree}, nil
}
func (b *histBuilder) grow(rows []int, depth int) (int, error) {
	if err := b.ctx.Err(); err != nil {
		return 0, err
	}
	total := moment{}
	for _, i := range rows {
		total = total.plus(moment{1, b.gradient[i], b.hessian[i]})
	}
	if !check.Finite(total.g) || !check.Finite(total.h) || !check.Finite(total.h+b.opts.L2) {
		return 0, learning.ErrNonFinite
	}
	v := total.g / (total.h + b.opts.L2)
	if b.opts.MaxLeafValue > 0 {
		v = max(-b.opts.MaxLeafValue, min(b.opts.MaxLeafValue, v))
	}
	if !check.Finite(v) {
		return 0, learning.ErrNonFinite
	}
	id := len(b.tree.nodes)
	b.tree.nodes = append(b.tree.nodes, node{feature: -1, value: v})
	b.tree.depth = max(b.tree.depth, depth)
	if depth >= b.opts.MaxDepth || len(rows) < b.opts.MinSamplesSplit || len(rows)/2 < b.opts.MinSamplesLeaf {
		return id, nil
	}
	parent := score(total, b.opts.L2)
	if !check.Finite(parent) {
		return 0, learning.ErrNonFinite
	}
	feature, cut := -1, 0
	best := max(b.opts.MinGain, math.Abs(parent)*1e-12)
	for f, cuts := range b.b.cuts {
		if err := b.ctx.Err(); err != nil {
			return 0, err
		}
		if len(cuts) == 0 {
			continue
		}
		hist := make([]moment, len(cuts)+1)
		for _, i := range rows {
			k := int(b.b.codes.At(i, f))
			hist[k] = hist[k].plus(moment{1, b.gradient[i], b.hessian[i]})
		}
		// Suffix moments avoid cancellation on tiny right-hand Hessians.
		right := make([]moment, len(hist))
		for j := len(hist) - 1; j >= 0; j-- {
			right[j] = hist[j]
			if j+1 < len(hist) {
				right[j] = right[j].plus(right[j+1])
			}
		}
		left := moment{}
		for k := range cuts {
			left = left.plus(hist[k])
			r := right[k+1]
			if left.n < b.opts.MinSamplesLeaf || r.n < b.opts.MinSamplesLeaf {
				continue
			}
			gain := score(left, b.opts.L2) + score(r, b.opts.L2) - parent
			if !check.Finite(gain) {
				return 0, learning.ErrNonFinite
			}
			if gain > best {
				feature, cut, best = f, k, gain
			}
		}
	}
	if feature < 0 {
		return id, nil
	}
	left, right := make([]int, 0, len(rows)), make([]int, 0, len(rows))
	for _, i := range rows {
		if int(b.b.codes.At(i, feature)) <= cut {
			left = append(left, i)
		} else {
			right = append(right, i)
		}
	}
	l, err := b.grow(left, depth+1)
	if err != nil {
		return 0, err
	}
	r, err := b.grow(right, depth+1)
	if err != nil {
		return 0, err
	}
	b.tree.nodes[id] = node{feature: feature, threshold: b.b.cuts[feature][cut], left: l, right: r}
	return id, nil
}
