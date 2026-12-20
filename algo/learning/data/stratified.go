package data

import (
	"go-toolkit/algo/learning"
	"math"
	"math/rand"
	"slices"
)

// StratifiedSplit partitions integer-labeled samples with a per-class test
// fraction. Every class needs at least two rows and appears in both splits.
// Test sizes are rounded up and clamped within each class. Results are
// disjoint and deterministic for a fixed label sequence and seed.
func StratifiedSplit(labels []int, testFraction float64, seed int64) (train, test []int, err error) {
	if len(labels) < 2 {
		return nil, nil, learning.ErrDimension
	}
	if !(testFraction > 0 && testFraction < 1) {
		return nil, nil, learning.ErrInvalidOption
	}
	groups := make(map[int][]int)
	for i, c := range labels {
		groups[c] = append(groups[c], i)
	}
	keys := make([]int, 0, len(groups))
	for c, g := range groups {
		if len(g) < 2 {
			return nil, nil, learning.ErrDimension
		}
		keys = append(keys, c)
	}
	slices.Sort(keys)
	rng := rand.New(rand.NewSource(seed))
	for _, c := range keys {
		g := groups[c]
		rng.Shuffle(len(g), func(i, j int) { g[i], g[j] = g[j], g[i] })
		n := max(1, min(len(g)-1, int(math.Ceil(float64(len(g))*testFraction))))
		test = append(test, g[:n]...)
		train = append(train, g[n:]...)
	}
	rng.Shuffle(len(train), func(i, j int) { train[i], train[j] = train[j], train[i] })
	rng.Shuffle(len(test), func(i, j int) { test[i], test[j] = test[j], test[i] })
	return train, test, nil
}
