package data

import (
	"go-toolkit/algo/learning"
	"math"
	"math/rand"
	"slices"
	"sort"
)

// Fold holds disjoint training and validation row indices.
type Fold struct{ Train, Test []int }

func partition(n int, tests [][]int) []Fold {
	out := make([]Fold, len(tests))
	for i, test := range tests {
		used := make([]bool, n)
		for _, j := range test {
			used[j] = true
		}
		train := make([]int, 0, n-len(test))
		for j := 0; j < n; j++ {
			if !used[j] {
				train = append(train, j)
			}
		}
		out[i] = Fold{train, slices.Clone(test)}
	}
	return out
}

// KFold partitions all rows into k nearly equal validation sets. Each row is
// used once for validation. Shuffle uses a local seeded RNG.
func KFold(n, k int, shuffle bool, seed int64) ([]Fold, error) {
	if k < 2 || k > n {
		return nil, learning.ErrDimension
	}
	p := make([]int, n)
	for i := range p {
		p[i] = i
	}
	if shuffle {
		rand.New(rand.NewSource(seed)).Shuffle(n, func(i, j int) { p[i], p[j] = p[j], p[i] })
	}
	tests := make([][]int, k)
	start := 0
	for i := range tests {
		size := n / k
		if i < n%k {
			size++
		}
		tests[i] = p[start : start+size]
		start += size
	}
	return partition(n, tests), nil
}

// StratifiedKFold distributes each class almost equally across folds. Each
// class must have at least k observations, guaranteeing representation.
func StratifiedKFold(labels []int, k int, shuffle bool, seed int64) ([]Fold, error) {
	if k < 2 || k > len(labels) {
		return nil, learning.ErrDimension
	}
	groups := map[int][]int{}
	for i, y := range labels {
		groups[y] = append(groups[y], i)
	}
	keys := make([]int, 0, len(groups))
	for y, g := range groups {
		if len(g) < k {
			return nil, learning.ErrDimension
		}
		keys = append(keys, y)
	}
	slices.Sort(keys)
	rng := rand.New(rand.NewSource(seed))
	tests := make([][]int, k)
	offset := 0
	for _, y := range keys {
		g := groups[y]
		if shuffle {
			rng.Shuffle(len(g), func(i, j int) { g[i], g[j] = g[j], g[i] })
		}
		for i, j := range g {
			f := (offset + i) % k
			tests[f] = append(tests[f], j)
		}
		offset = (offset + len(g)) % k
	}
	for _, t := range tests {
		slices.Sort(t)
	}
	return partition(len(labels), tests), nil
}

// GroupKFold assigns complete groups to validation folds, greedily balancing
// row counts. Equal-sized groups are assigned in first-observed order.
func GroupKFold[G comparable](groups []G, k int) ([]Fold, error) {
	if k < 2 || k > len(groups) {
		return nil, learning.ErrDimension
	}
	ids := map[G]int{}
	members := [][]int{}
	for i, g := range groups {
		id, ok := ids[g]
		if !ok {
			id = len(members)
			ids[g] = id
			members = append(members, nil)
		}
		members[id] = append(members[id], i)
	}
	if k > len(members) {
		return nil, learning.ErrDimension
	}
	sort.SliceStable(members, func(i, j int) bool { return len(members[i]) > len(members[j]) })
	tests := make([][]int, k)
	for _, g := range members {
		best := 0
		for f := 1; f < k; f++ {
			if len(tests[f]) < len(tests[best]) {
				best = f
			}
		}
		tests[best] = append(tests[best], g...)
	}
	for _, t := range tests {
		slices.Sort(t)
	}
	return partition(len(groups), tests), nil
}

// TimeSeriesSplit uses expanding training windows followed by a gap and a
// fixed-size test window. TestSize=0 selects n/(splits+1). MaxTrainSize=0
// means no training-window limit. Rows must be chronologically ordered.
type TimeSeriesOptions struct{ Splits, TestSize, Gap, MaxTrainSize int }

func TimeSeriesSplit(n int, o TimeSeriesOptions) ([]Fold, error) {
	if n < 2 || o.Splits < 2 || o.Splits >= n || o.TestSize < 0 || o.Gap < 0 || o.MaxTrainSize < 0 {
		return nil, learning.ErrInvalidOption
	}
	size := o.TestSize
	if size == 0 {
		size = n / (o.Splits + 1)
	}
	if size < 1 || size > (n-1)/o.Splits {
		return nil, learning.ErrDimension
	}
	first := n - size*o.Splits
	if o.Gap >= first {
		return nil, learning.ErrDimension
	}
	out := make([]Fold, o.Splits)
	for i := range out {
		start := first + i*size
		end := start - o.Gap
		lo := 0
		if o.MaxTrainSize > 0 {
			lo = max(0, end-o.MaxTrainSize)
		}
		tr := make([]int, end-lo)
		te := make([]int, size)
		for j := range tr {
			tr[j] = lo + j
		}
		for j := range te {
			te[j] = start + j
		}
		out[i] = Fold{tr, te}
	}
	return out, nil
}

// WeightedSample samples indices with replacement; zero-weight entries are
// never returned. Weights need not sum to one.
func WeightedSample(weights []float64, n int, seed int64) ([]int, error) {
	if len(weights) == 0 || n < 1 {
		return nil, learning.ErrDimension
	}
	var mx float64
	for _, w := range weights {
		if math.IsNaN(w) || math.IsInf(w, 0) || w < 0 {
			return nil, learning.ErrInvalidOption
		}
		mx = max(mx, w)
	}
	if mx == 0 {
		return nil, learning.ErrInvalidOption
	}
	cdf := make([]float64, len(weights))
	var sum float64
	for i, w := range weights {
		sum += w / mx
		cdf[i] = sum
	}
	rng := rand.New(rand.NewSource(seed))
	out := make([]int, n)
	for i := range out {
		v := rng.Float64() * sum
		if v >= sum {
			v = math.Nextafter(sum, 0)
		}
		out[i] = sort.Search(len(cdf), func(j int) bool { return cdf[j] > v })
	}
	return out, nil
}
