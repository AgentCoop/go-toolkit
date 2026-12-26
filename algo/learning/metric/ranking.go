package metric

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"math"
	"slices"
)

// NDCG evaluates already-ranked, nonnegative graded relevance at k. Gain
// is 2^relevance-1. Zero ideal gain returns zero.
func NDCG(relevance []float64, k int) (float64, error) {
	if k < 1 || k > len(relevance) {
		return 0, learning.ErrDimension
	}
	if err := check.Values(relevance); err != nil {
		return 0, err
	}
	for _, r := range relevance {
		if r < 0 {
			return 0, learning.ErrInvalidOption
		}
	}
	ideal := slices.Clone(relevance)
	slices.Sort(ideal)
	slices.Reverse(ideal)
	// Scale gains by 2^max relevance to avoid overflow.
	mx := ideal[0]
	gain := func(r float64) float64 { return math.Exp2(r-mx) * (-math.Expm1(-r * math.Ln2)) }
	a, b := 0., 0.
	for i := 0; i < k; i++ {
		d := math.Log2(float64(i) + 2)
		a += gain(relevance[i]) / d
		b += gain(ideal[i]) / d
	}
	return ratio(a, b), nil
}

// AveragePrecisionAtK evaluates a ranked binary relevance list; denominator
// is min(k,total relevant items in the provided list). No relevant items -> 0.
func AveragePrecisionAtK(relevance []int, k int) (float64, error) {
	if k < 1 || k > len(relevance) {
		return 0, learning.ErrDimension
	}
	total := 0
	for _, r := range relevance {
		if r != 0 && r != 1 {
			return 0, learning.ErrInvalidLabel
		}
		total += r
	}
	if total == 0 {
		return 0, nil
	}
	hits := 0
	v := 0.
	for i, r := range relevance[:k] {
		if r == 1 {
			hits++
			v += float64(hits) / float64(i+1)
		}
	}
	return v / float64(min(k, total)), nil
}
func MeanAveragePrecisionAtK(rankings [][]int, k int) (float64, error) {
	if len(rankings) == 0 {
		return 0, learning.ErrDimension
	}
	v := make([]float64, len(rankings))
	for i, r := range rankings {
		s, err := AveragePrecisionAtK(r, k)
		if err != nil {
			return 0, err
		}
		v[i] = s
	}
	return check.Mean(v)
}
