// Package gaussianprocess implements exact dense Gaussian process regression
// and binary classification using native Cholesky factorizations.
package gaussianprocess

import (
	"context"
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
)

type KernelKind uint8

const (
	RBF KernelKind = iota
	Matern32
	Matern52
	Linear
)

// Kernel specifies a positive-semidefinite isotropic covariance. Zero
// Variance or LengthScale selects 1. Linear uses scaled dot products.
type Kernel struct {
	Kind                  KernelKind
	Variance, LengthScale float64
}

func kernelOptions(k Kernel) (Kernel, error) {
	if k.Variance == 0 {
		k.Variance = 1
	}
	if k.LengthScale == 0 {
		k.LengthScale = 1
	}
	if k.Kind > Linear || !check.Finite(k.Variance) || k.Variance <= 0 || !check.Finite(k.LengthScale) || k.LengthScale <= 0 {
		return k, learning.ErrInvalidOption
	}
	return k, nil
}
func (k Kernel) Evaluate(a, b []float64) (float64, error) {
	k, err := kernelOptions(k)
	if err != nil {
		return 0, err
	}
	if err := check.Pair(a, b); err != nil {
		return 0, err
	}
	v := k.eval(a, b)
	if !check.Finite(v) {
		return 0, learning.ErrNonFinite
	}
	return v, nil
}
func (k Kernel) eval(a, b []float64) float64 {
	if k.Kind == Linear {
		v := 0.
		for j, x := range a {
			v = math.FMA(x/k.LengthScale, b[j]/k.LengthScale, v)
		}
		return k.Variance * v
	}
	r := 0.
	for j, x := range a {
		d := x - b[j]
		if math.IsInf(d, 0) {
			d = x/k.LengthScale - b[j]/k.LengthScale
		} else {
			d /= k.LengthScale
		}
		r = math.Hypot(r, d)
	}
	if math.IsInf(r, 1) {
		return 0
	}
	if r == 0 {
		return k.Variance
	}
	// Work in the log domain so a large signal variance can compensate
	// for a small correlation without premature exponential underflow.
	logVariance := math.Log(k.Variance)
	switch k.Kind {
	case RBF:
		return math.Exp(logVariance - .5*r*r)
	case Matern32:
		z := math.Sqrt(3) * r
		if z > 1500 {
			return 0
		}
		return math.Exp(logVariance + math.Log1p(z) - z)
	default:
		z := math.Sqrt(5) * r
		if z > 1500 {
			return 0
		}
		return math.Exp(logVariance + math.Log1p(z+z*z/3) - z)
	}
}
func gram(ctx context.Context, x dense.Matrix[float64], k Kernel, ridge float64) (dense.Matrix[float64], error) {
	a, err := dense.Zeros[float64](x.Rows(), x.Rows())
	if err != nil {
		return a, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return a, err
		}
		for j := 0; j <= i; j++ {
			v := k.eval(x.Row(i), x.Row(j))
			if i == j {
				v += ridge
			}
			if !check.Finite(v) {
				return a, learning.ErrNonFinite
			}
			a.Set(i, j, v)
			a.Set(j, i, v)
		}
	}
	return a, nil
}
func cross(k Kernel, x dense.Matrix[float64], row, dst []float64) error {
	for i := range dst {
		dst[i] = k.eval(x.Row(i), row)
	}
	return check.Values(dst)
}
func dot(a, b []float64) float64 {
	v := 0.
	for i, x := range a {
		v = math.FMA(x, b[i], v)
	}
	return v
}
func matvec(a dense.Matrix[float64], x []float64) []float64 {
	y := make([]float64, a.Rows())
	for i := range y {
		y[i] = dot(a.Row(i), x)
	}
	return y
}

// variance subtracts a positive quadratic form, tolerating only roundoff.
func variance(prior, reduction float64) (float64, error) {
	v := prior - reduction
	if !check.Finite(prior) || !check.Finite(reduction) || prior < 0 || reduction < 0 || v < -1e-8*max(prior, reduction) {
		return 0, learning.ErrNonFinite
	}
	return max(0, v), nil
}
