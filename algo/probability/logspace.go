// Package probability provides reusable probability arithmetic.
package probability

import "math"

// LogAddExp returns log(exp(a)+exp(b)), including infinite log weights.
func LogAddExp(a, b float64) float64 {
	if math.IsNaN(a) || math.IsNaN(b) {
		return math.NaN()
	}
	if math.IsInf(a, 1) || math.IsInf(b, 1) {
		return math.Inf(1)
	}
	if a < b {
		a, b = b, a
	}
	if math.IsInf(a, -1) {
		return a
	}
	return a + math.Log1p(math.Exp(b-a))
}

// LogSumExp returns log(sum(exp(v))) without exponentiating large values.
// An empty slice or all -Inf values yields -Inf.
func LogSumExp(v []float64) float64 {
	mx := math.Inf(-1)
	for _, a := range v {
		if math.IsNaN(a) {
			return a
		}
		mx = max(mx, a)
	}
	if math.IsInf(mx, 0) {
		return mx
	}
	sum := 0.
	for _, a := range v {
		sum += math.Exp(a - mx)
	}
	return mx + math.Log(sum)
}
func Sigmoid(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	v := math.Exp(x)
	return v / (1 + v)
}
func Softplus(x float64) float64 {
	if x > 0 {
		return x + math.Log1p(math.Exp(-x))
	}
	return math.Log1p(math.Exp(x))
}

// Digamma computes d(log Gamma(x))/dx for positive real x using recurrence
// and the asymptotic Bernoulli expansion. Invalid arguments yield NaN.
func Digamma(x float64) float64 {
	if !(x > 0) {
		return math.NaN()
	}
	if math.IsInf(x, 1) {
		return x
	}
	v := 0.
	for x < 8 {
		v -= 1 / x
		x++
	}
	r := 1 / x
	r2 := r * r
	return v + math.Log(x) - r/2 - r2*(1./12-r2*(1./120-r2*(1./252-r2*(1./240-r2/132))))
}
