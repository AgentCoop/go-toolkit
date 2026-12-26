package metric

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/ds/matrix/dense"
	"math"
)

// AdjustedRandIndex compares cluster assignments independent of label names.
// Identical pair partitions (including all-singletons) score one.
func AdjustedRandIndex(actual, predicted []int) (float64, error) {
	if len(actual) == 0 || len(actual) != len(predicted) {
		return 0, learning.ErrDimension
	}
	rows, cols := map[int]int{}, map[int]int{}
	cells := map[[2]int]int{}
	for i, a := range actual {
		b := predicted[i]
		rows[a]++
		cols[b]++
		cells[[2]int{a, b}]++
	}
	pair := func(n int) float64 { return float64(n) * float64(n-1) / 2 }
	sum := func(m map[int]int) float64 {
		var v float64
		for _, n := range m {
			v += pair(n)
		}
		return v
	}
	a, b := sum(rows), sum(cols)
	var c float64
	for _, n := range cells {
		c += pair(n)
	}
	total := pair(len(actual))
	if total == 0 {
		return 1, nil
	}
	expect := a / total * b
	den := (a+b)/2 - expect
	if den == 0 {
		return 1, nil
	}
	return (c - expect) / den, nil
}

// SilhouetteSamples computes exact Euclidean silhouette coefficients in
// O(n²*p) time and O(number of clusters) scratch. Singleton scores are zero.
func SilhouetteSamples(x dense.Matrix[float64], labels []int) ([]float64, error) {
	classes, encoded, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	if len(classes) < 2 || len(classes) >= x.Rows() {
		return nil, learning.ErrInvalidLabel
	}
	counts := make([]int, len(classes))
	for _, c := range encoded {
		counts[c]++
	}
	out := make([]float64, x.Rows())
	sums := make([]float64, len(classes))
	for i, c := range encoded {
		if counts[c] == 1 {
			continue
		}
		clear(sums)
		for j, k := range encoded {
			if i == j {
				continue
			}
			n := counts[k]
			if k == c {
				n--
			}
			sums[k] += mathx.Distance(x.Row(i), x.Row(j), false) / float64(n)
		}
		if err := check.Values(sums); err != nil {
			return nil, err
		}
		a, b := sums[c], math.Inf(1)
		for k, v := range sums {
			if k != c {
				b = min(b, v)
			}
		}
		if max(a, b) > 0 {
			out[i] = (b - a) / max(a, b)
		}
	}
	return out, nil
}
func SilhouetteScore(x dense.Matrix[float64], labels []int) (float64, error) {
	v, err := SilhouetteSamples(x, labels)
	if err != nil {
		return 0, err
	}
	return check.Mean(v)
}
