// Package num contains scalar and vector primitives shared by the host
// numerical algorithms. It is not a kernel backend.
package num

import (
	"math"
	"math/cmplx"
)

type Scalar interface{ float64 | complex128 }

func Real[T Scalar](v T) float64 {
	switch x := any(v).(type) {
	case float64:
		return x
	case complex128:
		return real(x)
	}
	panic("unreachable")
}
func Imag[T Scalar](v T) float64 {
	switch x := any(v).(type) {
	case float64:
		return 0
	case complex128:
		return imag(x)
	}
	panic("unreachable")
}
func FromReal[T Scalar](v float64) T {
	var zero T
	switch any(zero).(type) {
	case float64:
		return any(v).(T)
	case complex128:
		return any(complex(v, 0)).(T)
	}
	panic("unreachable")
}
func Conj[T Scalar](v T) T {
	if x, ok := any(v).(complex128); ok {
		return any(cmplx.Conj(x)).(T)
	}
	return v
}
func Abs[T Scalar](v T) float64 {
	switch x := any(v).(type) {
	case float64:
		return math.Abs(x)
	case complex128:
		return cmplx.Abs(x)
	}
	panic("unreachable")
}
func FiniteReal(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
func Finite[T Scalar](v T) bool { return FiniteReal(Real(v)) && FiniteReal(Imag(v)) }
func AllFinite[T Scalar](x []T) bool {
	for _, v := range x {
		if !Finite(v) {
			return false
		}
	}
	return true
}

// Norm is the scaled Euclidean norm; it avoids squaring large or tiny values.
func Norm[T Scalar](x []T) float64 {
	scale, ssq := 0., 1.
	for _, v := range x {
		a := Abs(v)
		if !FiniteReal(a) {
			return a
		}
		if a == 0 {
			continue
		}
		if scale < a {
			r := scale / a
			ssq = 1 + ssq*r*r
			scale = a
		} else {
			r := a / scale
			ssq += r * r
		}
	}
	return scale * math.Sqrt(ssq)
}

// Dot uses the Hermitian inner product x^H*y.
func Dot[T Scalar](x, y []T) T {
	var s T
	for i, v := range x {
		s += Conj(v) * y[i]
	}
	return s
}

// HermitianReal checks that a computed inner product is approximately real.
// The imaginary rounding-error bound scales with both vector norms.
func HermitianReal[T Scalar](dot T, x, y []T) (float64, bool) {
	if !Finite(dot) {
		return 0, false
	}
	im := math.Abs(Imag(dot))
	if im == 0 {
		return Real(dot), true
	}
	nx, ny := Norm(x), Norm(y)
	if nx == 0 || ny == 0 || !FiniteReal(nx) || !FiniteReal(ny) {
		return 0, false
	}
	return Real(dot), im/nx/ny <= 128*(math.Nextafter(1, 2)-1)
}
