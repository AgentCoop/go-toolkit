package loss

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"math"
)

// Hinge computes mean max(0,1-y*margin) for labels -1/+1.
func Hinge(labels, margins []float64) (float64, error) {
	if err := check.Pair(labels, margins); err != nil {
		return 0, err
	}
	n := float64(len(labels))
	v := 0.
	for i, y := range labels {
		if y != -1 && y != 1 {
			return 0, learning.ErrInvalidLabel
		}
		v += max(0, 1-y*margins[i]) / n
	}
	return finiteResult(v)
}

// Quantile computes the mean pinball loss with quantile in (0,1).
func Quantile(actual, predicted []float64, q float64) (float64, error) {
	if !(q > 0 && q < 1) {
		return 0, learning.ErrInvalidOption
	}
	if err := check.Pair(actual, predicted); err != nil {
		return 0, err
	}
	n := float64(len(actual))
	v := 0.
	for i, y := range actual {
		d := y - predicted[i]
		if d >= 0 {
			v += d / n * q
		} else {
			v += (-d / n) * (1 - q)
		}
	}
	return finiteResult(v)
}

// LogCosh computes mean log(cosh(prediction-actual)) without exponential overflow.
func LogCosh(actual, predicted []float64) (float64, error) {
	if err := check.Pair(actual, predicted); err != nil {
		return 0, err
	}
	n := float64(len(actual))
	v := 0.
	for i, y := range actual {
		d := math.Abs(predicted[i] - y)
		if d < 1 {
			s := math.Sinh(d / 2)
			v += math.Log1p(2*s*s) / n
		} else {
			v += d/n + (math.Log1p(math.Exp(-2*d))-math.Ln2)/n
		}
	}
	return finiteResult(v)
}
