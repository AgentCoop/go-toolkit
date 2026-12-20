// Package loss implements mean scalar losses on finite host vectors.
package loss

import (
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
)

// MSE returns the mean squared prediction error.
func MSE(actual, predicted []float64) (float64, error) {
	if err := check.Pair(actual, predicted); err != nil {
		return 0, err
	}
	n := math.Sqrt(float64(len(actual)))
	var norm float64
	for i, v := range actual {
		norm = math.Hypot(norm, (predicted[i]-v)/n)
	}
	return finiteResult(norm * norm)
}

// MAE returns the mean absolute prediction error.
func MAE(actual, predicted []float64) (float64, error) {
	if err := check.Pair(actual, predicted); err != nil {
		return 0, err
	}
	n := float64(len(actual))
	var total float64
	for i, v := range actual {
		total += math.Abs(predicted[i]-v) / n
	}
	return finiteResult(total)
}

// Huber is quadratic inside delta and linear outside. Delta is positive.
func Huber(actual, predicted []float64, delta float64) (float64, error) {
	if !check.Finite(delta) || delta <= 0 {
		return 0, learning.ErrInvalidOption
	}
	if err := check.Pair(actual, predicted); err != nil {
		return 0, err
	}
	n := float64(len(actual))
	var total float64
	for i, v := range actual {
		d := math.Abs(predicted[i] - v)
		if d <= delta {
			total += (0.5 * d / n) * d
		} else {
			total += (delta / n) * (d - 0.5*delta)
		}
	}
	return finiteResult(total)
}

// BinaryCrossEntropy accepts exact binary labels (0 or 1) and probabilities
// in [0,1]. An impossible predicted event has infinite loss; no clipping is
// performed. Invalid labels and probabilities are rejected.
func BinaryCrossEntropy(labels, probabilities []float64) (float64, error) {
	if err := check.Pair(labels, probabilities); err != nil {
		return 0, err
	}
	n := float64(len(labels))
	var total float64
	for i, y := range labels {
		p := probabilities[i]
		if y != 0 && y != 1 {
			return 0, learning.ErrInvalidLabel
		}
		if p < 0 || p > 1 {
			return 0, learning.ErrInvalidOption
		}
		if y == 1 {
			total -= math.Log(p) / n
		} else {
			total -= math.Log1p(-p) / n
		}
	}
	return total, nil
}

// BinaryCrossEntropyLogits computes BCE directly from logits, avoiding
// sigmoid rounding and log(0) for large finite logits.
func BinaryCrossEntropyLogits(labels, logits []float64) (float64, error) {
	if err := check.Pair(labels, logits); err != nil {
		return 0, err
	}
	n := float64(len(labels))
	var total float64
	for i, y := range labels {
		if y != 0 && y != 1 {
			return 0, learning.ErrInvalidLabel
		}
		z := logits[i]
		if y == 1 {
			z = -z
		}
		total += max(z, 0)/n + math.Log1p(math.Exp(-math.Abs(z)))/n
	}
	return finiteResult(total)
}
func finiteResult(v float64) (float64, error) {
	if !check.Finite(v) {
		return 0, learning.ErrNonFinite
	}
	return v, nil
}
