// Package dae provides implicit discretizations of F(x,t)+dQ(x,t)/dt=0.
package dae

import (
	"fmt"
	"math"
)

type Method string

const (
	BackwardEuler Method = "backward_euler"
	Trapezoidal   Method = "trapezoidal"
	BDF2          Method = "bdf2"
)

// Formula represents F + PreviousStatic*Fprev + Alpha*(Q-Qprev)
// + Older*(Qprev-Qolder). Difference form reduces cancellation.
type Formula struct {
	Alpha, Older, PreviousStatic float64
	Order                        int
}

// Implicit chooses the formula for step h and previous accepted step.
// BDF2 starts with backward Euler when no older state is available.
// Extreme BDF2 step growth falls back to BE for zero stability.
func Implicit(method Method, h, previousStep float64) (Formula, error) {
	if h <= 0 || math.IsNaN(h) || math.IsInf(h, 0) || previousStep < 0 || math.IsNaN(previousStep) || math.IsInf(previousStep, 0) {
		return Formula{}, fmt.Errorf("dae: invalid step")
	}
	var f Formula
	switch method {
	case BackwardEuler:
		f = Formula{Alpha: 1 / h, Order: 1}
	case Trapezoidal:
		f = Formula{Alpha: 2 / h, PreviousStatic: 1, Order: 2}
	case BDF2:
		r := h / previousStep
		if previousStep == 0 || r >= 1+math.Sqrt(2) {
			f = Formula{Alpha: 1 / h, Order: 1}
		} else {
			f = Formula{Alpha: (1 + 2*r) / (1 + r) / h, Older: -r * r / (1 + r) / h, Order: 2}
		}
	default:
		return Formula{}, fmt.Errorf("dae: unknown implicit method %q", method)
	}
	if math.IsInf(f.Alpha, 0) || math.IsInf(f.Older, 0) {
		return Formula{}, fmt.Errorf("dae: nonfinite integration coefficient")
	}
	return f, nil
}
func (f Formula) Residual(static, charge, prevStatic, prevCharge, olderCharge float64) float64 {
	return static + f.PreviousStatic*prevStatic + f.Alpha*(charge-prevCharge) + f.Older*(prevCharge-olderCharge)
}
func (f Formula) Jacobian(g, c float64) float64 { return g + f.Alpha*c }
