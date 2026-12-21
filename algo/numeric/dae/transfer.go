package dae

import (
	"context"
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"go-toolkit/algo/numeric/linalg/direct"
)

// Transfer is a proper real rational transfer function with equal-length,
// ascending coefficient vectors (pad the numerator with zero coefficients).
// It uses a normalized controllable companion realization with no topology
// dependence. The denominator must have nonzero leading and DC terms.
type Transfer struct {
	a, b        []float64
	output      []float64
	feedthrough float64
}

func NewTransfer(numerator, denominator []float64) (*Transfer, error) {
	if len(numerator) != len(denominator) || len(denominator) < 1 || len(denominator) > 17 {
		return nil, fmt.Errorf("dae: invalid transfer order")
	}
	n := len(denominator) - 1
	if denominator[n] == 0 || denominator[0] == 0 {
		return nil, fmt.Errorf("dae: transfer requires nonzero leading and DC denominator")
	}
	a, b := slices.Clone(denominator), slices.Clone(numerator)
	lead := a[n]
	for i := range a {
		a[i] /= lead
		b[i] /= lead
		if !finiteTransfer(a[i]) || !finiteTransfer(b[i]) {
			return nil, fmt.Errorf("dae: nonfinite transfer coefficient")
		}
	}
	if a[0] == 0 {
		return nil, fmt.Errorf("dae: normalized DC denominator underflow")
	}
	out := make([]float64, n)
	for i := range out {
		out[i] = b[i] - b[n]*a[i]
		if !finiteTransfer(out[i]) {
			return nil, fmt.Errorf("dae: nonfinite realization")
		}
	}
	return &Transfer{a: a, b: b, output: out, feedthrough: b[n]}, nil
}
func finiteTransfer(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }
func (t *Transfer) Order() int      { return len(t.a) - 1 }
func (t *Transfer) DCGain() float64 { return t.b[0] / t.a[0] }
func (t *Transfer) Equilibrium(u float64) []float64 {
	x := make([]float64, t.Order())
	if len(x) > 0 {
		x[0] = u / t.a[0]
	}
	return x
}
func (t *Transfer) Output(x []float64, u float64) float64 {
	y := t.feedthrough * u
	for i, c := range t.output {
		y += c * x[i]
	}
	return y
}
func (t *Transfer) Response(frequency float64) (complex128, error) {
	if frequency < 0 || !finiteTransfer(frequency) {
		return 0, fmt.Errorf("dae: invalid frequency")
	}
	s := complex(0, 2*math.Pi*frequency)
	eval := func(c []float64) complex128 {
		var v complex128
		for i := len(c) - 1; i >= 0; i-- {
			v = v*s + complex(c[i], 0)
		}
		return v
	}
	a, b := eval(t.a), eval(t.b)
	if a == 0 {
		return 0, fmt.Errorf("dae: transfer pole at requested frequency")
	}
	h := b / a
	if !finiteTransfer(real(h)) || !finiteTransfer(imag(h)) || math.IsInf(cmplx.Abs(h), 0) {
		return 0, fmt.Errorf("dae: nonfinite transfer response")
	}
	return h, nil
}

// StepAffine eliminates the local implicit dynamic states. Returned vectors
// offset and gain satisfy x_new=offset+gain*u_new. Previous and older are the
// accepted companion states. This is equivalent to stamping the eliminated
// linear state equations and retains the exact input Jacobian.
func (t *Transfer) StepAffine(ctx context.Context, f Formula, previous, older []float64, previousInput float64) (offset, gain []float64, err error) {
	n := t.Order()
	if ctx == nil || len(previous) != n || len(older) != n || f.Alpha <= 0 || !finiteTransfer(f.Alpha) || !finiteTransfer(f.Older) || !finiteTransfer(f.PreviousStatic) {
		return nil, nil, fmt.Errorf("dae: invalid transfer history/formula")
	}
	if e := ctx.Err(); e != nil {
		return nil, nil, e
	}
	if n == 0 {
		return []float64{}, []float64{}, nil
	}
	a := make([]float64, n*n)
	offset = make([]float64, n)
	gain = make([]float64, n)
	for i := 0; i < n; i++ {
		a[i*n+i] = f.Alpha
		offset[i] = f.Alpha*previous[i] - f.Older*(previous[i]-older[i])
		if i < n-1 {
			a[i*n+i+1] = -1
			offset[i] += f.PreviousStatic * previous[i+1]
		} else {
			rhs := previousInput
			for j := 0; j < n; j++ {
				a[i*n+j] += t.a[j]
				rhs -= t.a[j] * previous[j]
			}
			offset[i] += f.PreviousStatic * rhs
			gain[i] = 1
		}
	}
	if err = direct.SolveInPlace(ctx, n, slices.Clone(a), offset); err != nil {
		return nil, nil, err
	}
	if err = direct.SolveInPlace(ctx, n, a, gain); err != nil {
		return nil, nil, err
	}
	return offset, gain, nil
}
