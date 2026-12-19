// Package timestepping provides problem-independent adaptive step control.
package timestepping

import "math"

// Factor returns a bounded proportional step-size multiplier given a
// normalized local error (acceptance threshold 1) and the exponent of the
// error's leading power of the step size. Nonfinite errors shrink the step.
// Rejected steps never grow; the caller handles min/max step and endpoints.
func Factor(normalizedError float64, errorPower int, accepted bool) float64 {
	if errorPower < 1 || math.IsNaN(normalizedError) || math.IsInf(normalizedError, 0) || normalizedError < 0 {
		return .2
	}
	if normalizedError == 0 {
		if accepted {
			return 5
		}
		return .5
	}
	f := .9 * math.Pow(normalizedError, -1/float64(errorPower))
	if accepted {
		return max(.2, min(5, f))
	}
	return max(.2, min(.5, f))
}
