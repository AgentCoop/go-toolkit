// Package metric evaluates detached host predictions.
package metric

import (
	"math"
	"sort"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/loss"
)

func MSE(actual, predicted []float64) (float64, error) { return loss.MSE(actual, predicted) }
func MAE(actual, predicted []float64) (float64, error) { return loss.MAE(actual, predicted) }
func RMSE(actual, predicted []float64) (float64, error) {
	if err := check.Pair(actual, predicted); err != nil {
		return 0, err
	}
	var norm float64
	n := math.Sqrt(float64(len(actual)))
	for i, v := range actual {
		norm = math.Hypot(norm, (predicted[i]-v)/n)
	}
	if !check.Finite(norm) {
		return 0, learning.ErrNonFinite
	}
	return norm, nil
}

// R2 returns the coefficient of determination. Constant targets return 1
// for perfect predictions and 0 otherwise.
func R2(actual, predicted []float64) (float64, error) {
	if err := check.Pair(actual, predicted); err != nil {
		return 0, err
	}
	constant := true
	for _, v := range actual {
		if v != actual[0] {
			constant = false
			break
		}
	}
	if constant {
		for i, v := range actual {
			if v != predicted[i] {
				return 0, nil
			}
		}
		return 1, nil
	}
	mean, err := check.Mean(actual)
	if err != nil {
		return 0, err
	}
	n := math.Sqrt(float64(len(actual)))
	var res, dev float64
	for i, v := range actual {
		res = math.Hypot(res, (v-predicted[i])/n)
		dev = math.Hypot(dev, (v-mean)/n)
	}
	if dev == 0 || !check.Finite(res) || !check.Finite(dev) {
		return 0, learning.ErrNonFinite
	}
	q := res / dev
	r := 1 - q*q
	if !check.Finite(r) {
		return 0, learning.ErrNonFinite
	}
	return r, nil
}

// Accuracy works with any comparable labels.
func Accuracy[T comparable](actual, predicted []T) (float64, error) {
	if len(actual) == 0 || len(actual) != len(predicted) {
		return 0, learning.ErrDimension
	}
	var correct int
	for i, v := range actual {
		if v == predicted[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(actual)), nil
}

// Confusion holds counts for labels 0 and 1; class 1 is positive.
type Confusion struct{ TP, TN, FP, FN int }

func BinaryConfusion(actual, predicted []int) (Confusion, error) {
	if len(actual) == 0 || len(actual) != len(predicted) {
		return Confusion{}, learning.ErrDimension
	}
	var c Confusion
	for i, a := range actual {
		p := predicted[i]
		if (a != 0 && a != 1) || (p != 0 && p != 1) {
			return Confusion{}, learning.ErrInvalidLabel
		}
		switch {
		case a == 1 && p == 1:
			c.TP++
		case a == 0 && p == 0:
			c.TN++
		case a == 0 && p == 1:
			c.FP++
		default:
			c.FN++
		}
	}
	return c, nil
}
func ratio(a, b float64) float64 {
	if b == 0 {
		return 0
	}
	return a / b
}
func (c Confusion) Precision() float64 { return ratio(float64(c.TP), float64(c.TP)+float64(c.FP)) }
func (c Confusion) Recall() float64    { return ratio(float64(c.TP), float64(c.TP)+float64(c.FN)) }
func (c Confusion) F1() float64 {
	return ratio(2*float64(c.TP), 2*float64(c.TP)+float64(c.FP)+float64(c.FN))
}
func (c Confusion) Accuracy() float64 {
	return ratio(float64(c.TP)+float64(c.TN), float64(c.TP)+float64(c.TN)+float64(c.FP)+float64(c.FN))
}

// ROCAUC computes rank-based binary ROC area, assigning tied scores half
// credit. Both classes must be represented. Higher scores indicate class 1.
func ROCAUC(labels []int, scores []float64) (float64, error) {
	if len(labels) == 0 || len(labels) != len(scores) {
		return 0, learning.ErrDimension
	}
	if err := check.Values(scores); err != nil {
		return 0, err
	}
	type item struct {
		score float64
		label int
	}
	items := make([]item, len(labels))
	var positives int
	for i, y := range labels {
		if y != 0 && y != 1 {
			return 0, learning.ErrInvalidLabel
		}
		positives += y
		items[i] = item{scores[i], y}
	}
	negatives := len(labels) - positives
	if positives == 0 || negatives == 0 {
		return 0, learning.ErrInvalidLabel
	}
	sort.Slice(items, func(i, j int) bool { return items[i].score < items[j].score })
	var negBefore int
	var auc float64
	for i := 0; i < len(items); {
		j := i
		var pos, neg int
		for j < len(items) && items[j].score == items[i].score {
			if items[j].label == 1 {
				pos++
			} else {
				neg++
			}
			j++
		}
		auc += (float64(pos) / float64(positives)) * ((float64(negBefore) + 0.5*float64(neg)) / float64(negatives))
		negBefore += neg
		i = j
	}
	return min(1, max(0, auc)), nil
}
