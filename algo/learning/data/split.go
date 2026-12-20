// Package data provides deterministic dataset partitioning and batch indices.
package data

import (
	"math"
	"math/rand"

	"go-toolkit/algo/learning"
	"go-toolkit/ds/matrix/dense"
)

// Split returns disjoint shuffled train and test row indices. Test size is
// the ceiling of n*testFraction, clamped to [1,n-1]. Same seed gives the
// same split; no global random state is changed.
func Split(n int, testFraction float64, seed int64) (train, test []int, err error) {
	if n < 2 {
		return nil, nil, learning.ErrDimension
	}
	if !(testFraction > 0 && testFraction < 1) {
		return nil, nil, learning.ErrInvalidOption
	}
	k := max(1, min(n-1, int(math.Ceil(float64(n)*testFraction))))
	p := rand.New(rand.NewSource(seed)).Perm(n)
	return p[k:n:n], p[:k:k], nil
}

// Batches partitions indices into fresh batches, keeping a final partial
// batch. With shuffle enabled, the seed controls a local permutation.
func Batches(n, batchSize int, shuffle bool, seed int64) ([][]int, error) {
	if n < 1 || batchSize < 1 {
		return nil, learning.ErrDimension
	}
	var p []int
	if shuffle {
		p = rand.New(rand.NewSource(seed)).Perm(n)
	} else {
		p = make([]int, n)
		for i := range p {
			p[i] = i
		}
	}
	out := make([][]int, 0, 1+(n-1)/batchSize)
	for start := 0; start < n; {
		end := start + min(batchSize, n-start)
		out = append(out, p[start:end:end])
		start = end
	}
	return out, nil
}

// SelectRows copies rows in index order; repeats are allowed.
func SelectRows[T any](x dense.Matrix[T], indices []int) (dense.Matrix[T], error) {
	if !x.Valid() {
		return dense.Matrix[T]{}, learning.ErrDimension
	}
	for _, i := range indices {
		if i < 0 || i >= x.Rows() {
			return dense.Matrix[T]{}, learning.ErrDimension
		}
	}
	out, err := dense.Zeros[T](len(indices), x.Cols())
	if err != nil {
		return dense.Matrix[T]{}, learning.ErrDimension
	}
	for i, j := range indices {
		copy(out.Row(i), x.Row(j))
	}
	return out, nil
}

// Select copies labels or other row-aligned values.
func Select[T any](values []T, indices []int) ([]T, error) {
	for _, i := range indices {
		if i < 0 || i >= len(values) {
			return nil, learning.ErrDimension
		}
	}
	out := make([]T, len(indices))
	for i, j := range indices {
		out[i] = values[j]
	}
	return out, nil
}
