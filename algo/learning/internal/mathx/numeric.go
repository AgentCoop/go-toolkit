// Package mathx contains numerical helpers shared by classical learning models.
package mathx

import (
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
)

// Distance computes the Euclidean or Manhattan distance between equal-length
// finite vectors. Hypot avoids intermediate overflow in Euclidean distances.
func Distance(a, b []float64, manhattan bool) float64 {
	var d float64
	for i, v := range a {
		diff := math.Abs(v - b[i])
		if manhattan {
			d += diff
		} else {
			d = math.Hypot(d, diff)
		}
	}
	return d
}

// ScaledSquaredDistance computes sum(((a-b)/scale)^2); splitting subtraction
// handles finite inputs of opposite sign whose difference overflows.
func ScaledSquaredDistance(a, b []float64, scale float64) float64 {
	var sum float64
	for i, v := range a {
		d := v - b[i]
		if math.IsInf(d, 0) {
			d = v/scale - b[i]/scale
		} else {
			d /= scale
		}
		sum += d * d
	}
	return sum
}

// NormalizeLogs overwrites the log weights with unit-sum probabilities,
// returning their log-sum-exp. At least one log weight must be finite.
func NormalizeLogs(logs []float64) (float64, error) {
	if len(logs) == 0 {
		return 0, learning.ErrDimension
	}
	maxLog := math.Inf(-1)
	for _, z := range logs {
		if math.IsNaN(z) || math.IsInf(z, 1) {
			return 0, learning.ErrNonFinite
		}
		maxLog = max(maxLog, z)
	}
	if !check.Finite(maxLog) {
		return 0, learning.ErrNonFinite
	}
	var sum float64
	for i, z := range logs {
		logs[i] = math.Exp(z - maxLog)
		sum += logs[i]
	}
	for i := range logs {
		logs[i] /= sum
	}
	out := maxLog + math.Log(sum)
	if !check.Finite(out) {
		return 0, learning.ErrNonFinite
	}
	return out, nil
}

// Argmax selects the first maximal entry. Callers pass a nonempty slice.
func Argmax(x []float64) int {
	best := 0
	for i, v := range x[1:] {
		if v > x[best] {
			best = i + 1
		}
	}
	return best
}
