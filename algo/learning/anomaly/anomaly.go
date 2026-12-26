// Package anomaly implements unsupervised outlier detection. Scores increase
// with anomalousness. Prediction labels are Normal (0) or Outlier (1).
package anomaly

import (
	"math"
	"slices"
	"sort"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
)

const (
	Normal  = 0
	Outlier = 1
)

func validContamination(v float64) bool { return check.Finite(v) && v >= 0 && v <= .5 }

// threshold uses the empirical (1-contamination) quantile. Strict comparison
// keeps ties normal; the achieved outlier fraction can be smaller than requested.
func threshold(scores []float64, contamination, defaultValue float64) float64 {
	if contamination == 0 {
		return defaultValue
	}
	s := slices.Clone(scores)
	sort.Float64s(s)
	return s[max(0, min(len(s)-1, int(math.Ceil((1-contamination)*float64(len(s))))-1))]
}
func labels(scores []float64, t float64) []int {
	out := make([]int, len(scores))
	for i, s := range scores {
		if s > t {
			out[i] = Outlier
		}
	}
	return out
}
func validThreshold(t float64) error {
	if !check.Finite(t) || t < 0 {
		return learning.ErrInvalidOption
	}
	return nil
}
