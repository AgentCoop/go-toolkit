package anomaly

import (
	"context"
	"math"
	"math/rand"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/ds/matrix/dense"
)

// IsolationOptions selects random isolation trees. SampleSize defaults to
// min(256,n), Trees to 100 and MaxDepth to ceil(log2(SampleSize)).
// Zero contamination uses the conventional 0.5 score threshold.
type IsolationOptions struct {
	Trees, SampleSize, MaxDepth int
	Seed                        int64
	Contamination               float64
}
type isolationNode struct {
	Feature, Left, Right, Size int
	Threshold                  float64
}
type IsolationForest struct {
	features, sampleSize int
	trees                [][]isolationNode
	limit                float64
	correction           []float64
}

func (m *IsolationForest) Threshold() float64 {
	if m == nil {
		return 0
	}
	return m.limit
}
func (m *IsolationForest) TreeCount() int {
	if m == nil {
		return 0
	}
	return len(m.trees)
}

// isolationCorrection contains expected unsuccessful search depths c(n).
func isolationCorrection(n int) []float64 {
	n = min(n, 1024)
	c := make([]float64, n+1)
	h := 0.
	for k := 2; k <= n; k++ {
		h += 1 / float64(k-1)
		c[k] = 2*h - 2*float64(k-1)/float64(k)
	}
	return c
}

// expectedPath uses the exact tabulated harmonic numbers for small leaves
// and the Euler–Maclaurin expansion for larger ones. This also keeps restored
// state memory bounded even for very large subsamples.
func (m *IsolationForest) expectedPath(n int) float64 {
	if n < len(m.correction) {
		return m.correction[n]
	}
	x := float64(n - 1)
	inv := 1 / x
	inv2 := inv * inv
	h := math.Log(x) + 0.5772156649015328606 + inv/2 - inv2/12 + inv2*inv2/120
	return 2*h - 2*float64(n-1)/float64(n)
}

func buildIsolation(ctx context.Context, x dense.Matrix[float64], idx []int, depth, limit int, rng *rand.Rand, nodes *[]isolationNode) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	at := len(*nodes)
	*nodes = append(*nodes, isolationNode{Feature: -1, Left: -1, Right: -1, Size: len(idx)})
	if depth >= limit || len(idx) <= 1 {
		return at, nil
	}
	// Select uniformly among nonconstant coordinates via reservoir sampling.
	feature, count := -1, 0
	lo, hi := 0., 0.
	for j := 0; j < x.Cols(); j++ {
		a, b := x.At(idx[0], j), x.At(idx[0], j)
		for _, i := range idx[1:] {
			v := x.At(i, j)
			a = min(a, v)
			b = max(b, v)
		}
		if a < b {
			count++
			if rng.Intn(count) == 0 {
				feature, lo, hi = j, a, b
			}
		}
	}
	if feature < 0 {
		return at, nil
	}
	u := rng.Float64()
	split := (1-u)*lo + u*hi
	if !check.Finite(split) {
		return 0, learning.ErrNonFinite
	}
	if split >= hi {
		split = math.Nextafter(hi, lo)
	}
	if split < lo {
		split = lo
	}
	// Partition in place; <= goes left consistently in fit and prediction.
	l, r := 0, len(idx)-1
	for l <= r {
		if x.At(idx[l], feature) <= split {
			l++
		} else {
			idx[l], idx[r] = idx[r], idx[l]
			r--
		}
	}
	if l == 0 || l == len(idx) {
		return at, nil
	}
	left, err := buildIsolation(ctx, x, idx[:l], depth+1, limit, rng, nodes)
	if err != nil {
		return 0, err
	}
	right, err := buildIsolation(ctx, x, idx[l:], depth+1, limit, rng, nodes)
	if err != nil {
		return 0, err
	}
	(*nodes)[at] = isolationNode{feature, left, right, len(idx), split}
	return at, nil
}

// FitIsolationForest trains independent random trees without replacement
// within each subsample. A fixed seed makes training reproducible.
func FitIsolationForest(ctx context.Context, x dense.Matrix[float64], o IsolationOptions) (*IsolationForest, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	n := x.Rows()
	if n < 2 {
		return nil, learning.ErrDimension
	}
	if o.Trees == 0 {
		o.Trees = 100
	}
	if o.SampleSize == 0 {
		o.SampleSize = min(256, n)
	}
	if o.MaxDepth == 0 && o.SampleSize > 1 {
		o.MaxDepth = int(math.Ceil(math.Log2(float64(o.SampleSize))))
	}
	if o.Trees < 1 || o.SampleSize < 2 || o.SampleSize > n || o.MaxDepth < 1 || !validContamination(o.Contamination) {
		return nil, learning.ErrInvalidOption
	}
	m := &IsolationForest{x.Cols(), o.SampleSize, make([][]isolationNode, o.Trees), .5, isolationCorrection(o.SampleSize)}
	rng := rand.New(rand.NewSource(o.Seed))
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	for t := range m.trees {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for i := 0; i < o.SampleSize; i++ {
			j := i + rng.Intn(n-i)
			idx[i], idx[j] = idx[j], idx[i]
		}
		sample := append([]int(nil), idx[:o.SampleSize]...)
		if _, err := buildIsolation(ctx, x, sample, 0, o.MaxDepth, rng, &m.trees[t]); err != nil {
			return nil, err
		}
	}
	if o.Contamination > 0 {
		s, err := m.ScoreSamplesContext(ctx, x)
		if err != nil {
			return nil, err
		}
		m.limit = threshold(s, o.Contamination, .5)
	}
	return m, nil
}
func (m *IsolationForest) ScoreSamples(x dense.Matrix[float64]) ([]float64, error) {
	return m.ScoreSamplesContext(context.Background(), x)
}
func (m *IsolationForest) ScoreSamplesContext(ctx context.Context, x dense.Matrix[float64]) ([]float64, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return nil, err
	}
	s := make([]float64, x.Rows())
	for i := range s {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		row := x.Row(i)
		path := 0.
		for _, tree := range m.trees {
			at, depth := 0, 0
			for {
				a := tree[at]
				if a.Feature < 0 {
					path += (float64(depth) + m.expectedPath(a.Size)) / float64(len(m.trees))
					break
				}
				if row[a.Feature] <= a.Threshold {
					at = a.Left
				} else {
					at = a.Right
				}
				depth++
			}
		}
		s[i] = math.Exp2(-path / m.expectedPath(m.sampleSize))
	}
	return s, nil
}
func (m *IsolationForest) Predict(x dense.Matrix[float64]) ([]int, error) {
	s, err := m.ScoreSamples(x)
	if err != nil {
		return nil, err
	}
	return labels(s, m.limit), nil
}

type isolationState struct {
	Features, SampleSize int
	Trees                [][]isolationNode
	Threshold            float64
}

func (m *IsolationForest) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("anomaly.isolation-forest", isolationState{m.features, m.sampleSize, m.trees, m.limit})
}
func (m *IsolationForest) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s isolationState
	if err := modelio.Decode(b, "anomaly.isolation-forest", &s); err != nil {
		return err
	}
	if s.Features < 1 || s.SampleSize < 2 || len(s.Trees) < 1 || validThreshold(s.Threshold) != nil || s.Threshold > 1 {
		return learning.ErrInvalidOption
	}
	for _, tree := range s.Trees {
		if len(tree) < 1 || tree[0].Size != s.SampleSize {
			return learning.ErrInvalidOption
		}
		seen := make([]bool, len(tree))
		stack := []int{0}
		count := 0
		for len(stack) > 0 {
			i := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if i < 0 || i >= len(tree) || seen[i] {
				return learning.ErrInvalidOption
			}
			seen[i] = true
			count++
			a := tree[i]
			if a.Size < 1 || a.Size > s.SampleSize || !check.Finite(a.Threshold) {
				return learning.ErrInvalidOption
			}
			if a.Feature == -1 {
				if a.Left != -1 || a.Right != -1 {
					return learning.ErrInvalidOption
				}
				continue
			}
			if a.Feature < 0 || a.Feature >= s.Features || a.Left <= i || a.Right <= i || a.Left >= len(tree) || a.Right >= len(tree) || a.Left == a.Right || tree[a.Left].Size < 1 || tree[a.Right].Size < 1 || tree[a.Left].Size >= a.Size || tree[a.Right].Size != a.Size-tree[a.Left].Size {
				return learning.ErrInvalidOption
			}
			stack = append(stack, a.Left, a.Right)
		}
		if count != len(tree) {
			return learning.ErrInvalidOption
		}
	}
	*m = IsolationForest{s.Features, s.SampleSize, s.Trees, s.Threshold, isolationCorrection(s.SampleSize)}
	return nil
}
