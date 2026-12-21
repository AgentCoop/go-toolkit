// Package polynomial provides immutable real and complex polynomials in
// ascending monomial coefficient order. Storage and arithmetic use double
// precision; the zero polynomial has degree -1.
package polynomial

import (
	"errors"
	"math"
	"slices"

	"go-toolkit/algo/numeric/internal/num"
)

type Scalar interface{ float64 | complex128 }

var (
	ErrNonFinite      = errors.New("polynomial: nonfinite coefficient or intermediate")
	ErrDivisionByZero = errors.New("polynomial: division by the zero polynomial")
	ErrDimension      = errors.New("polynomial: invalid size")
	ErrIndeterminate  = errors.New("polynomial: zero polynomial has infinitely many roots")
	ErrNoConvergence  = errors.New("polynomial: root iteration did not converge")
	ErrInvalidOptions = errors.New("polynomial: invalid root options")
)

// Polynomial owns canonical coefficients. Its zero value is zero.
type Polynomial[T Scalar] struct{ c []T }

func canonical[T Scalar](v []T) (Polynomial[T], error) {
	if !num.AllFinite(v) {
		return Polynomial[T]{}, ErrNonFinite
	}
	end := len(v)
	for end > 0 && v[end-1] == 0 {
		end--
	}
	if end == 0 {
		return Polynomial[T]{}, nil
	}
	return Polynomial[T]{v[:end:end]}, nil
}

// New copies coefficients c[0] + c[1]*x + ... and removes trailing zeros.
func New[T Scalar](coefficients []T) (Polynomial[T], error) {
	return canonical(slices.Clone(coefficients))
}
func (p Polynomial[T]) Coefficients() []T { return slices.Clone(p.c) }
func (p Polynomial[T]) Degree() int       { return len(p.c) - 1 }
func (p Polynomial[T]) IsZero() bool      { return len(p.c) == 0 }

// Eval evaluates by Horner's method. Like scalar arithmetic it may return
// nonfinite values when the mathematical result is unrepresentable.
func (p Polynomial[T]) Eval(x T) T {
	var y T
	for i := len(p.c) - 1; i >= 0; i-- {
		y = y*x + p.c[i]
	}
	return y
}

// EvalDerivative computes p(x) and p'(x) in a single Horner pass.
func (p Polynomial[T]) EvalDerivative(x T) (value, derivative T) {
	for i := len(p.c) - 1; i >= 0; i-- {
		derivative = derivative*x + value
		value = value*x + p.c[i]
	}
	return
}
func (p Polynomial[T]) Derivative() (Polynomial[T], error) {
	if len(p.c) < 2 {
		return Polynomial[T]{}, nil
	}
	v := make([]T, len(p.c)-1)
	for i := 1; i < len(p.c); i++ {
		v[i-1] = num.FromReal[T](float64(i)) * p.c[i]
	}
	return canonical(v)
}
func (p Polynomial[T]) Antiderivative(constant T) (Polynomial[T], error) {
	if len(p.c) == math.MaxInt {
		return Polynomial[T]{}, ErrDimension
	}
	v := make([]T, len(p.c)+1)
	v[0] = constant
	for i, c := range p.c {
		v[i+1] = c / num.FromReal[T](float64(i+1))
	}
	return canonical(v)
}
func (p Polynomial[T]) DefiniteIntegral(a, b T) (T, error) {
	q, err := p.Antiderivative(0)
	if err != nil {
		return 0, err
	}
	v := q.Eval(b) - q.Eval(a)
	if !num.Finite(v) {
		return 0, ErrNonFinite
	}
	return v, nil
}
func (p Polynomial[T]) Add(q Polynomial[T]) (Polynomial[T], error) {
	v := make([]T, max(len(p.c), len(q.c)))
	copy(v, p.c)
	for i, c := range q.c {
		v[i] += c
	}
	return canonical(v)
}
func (p Polynomial[T]) Sub(q Polynomial[T]) (Polynomial[T], error) {
	v := make([]T, max(len(p.c), len(q.c)))
	copy(v, p.c)
	for i, c := range q.c {
		v[i] -= c
	}
	return canonical(v)
}
func (p Polynomial[T]) Scale(a T) (Polynomial[T], error) {
	if !num.Finite(a) {
		return Polynomial[T]{}, ErrNonFinite
	}
	v := make([]T, len(p.c))
	for i, c := range p.c {
		v[i] = a * c
	}
	return canonical(v)
}
func (p Polynomial[T]) Mul(q Polynomial[T]) (Polynomial[T], error) {
	if p.IsZero() || q.IsZero() {
		return Polynomial[T]{}, nil
	}
	if len(q.c)-1 > math.MaxInt-len(p.c) {
		return Polynomial[T]{}, ErrDimension
	}
	v := make([]T, len(p.c)+len(q.c)-1)
	for i, a := range p.c {
		for j, b := range q.c {
			v[i+j] += a * b
		}
	}
	return canonical(v)
}

// DivMod computes the floating-point quotient and remainder (degree below
// the divisor degree) by long division. It does not require exact divisibility.
func (p Polynomial[T]) DivMod(q Polynomial[T]) (quotient, remainder Polynomial[T], err error) {
	if q.IsZero() {
		err = ErrDivisionByZero
		return
	}
	if p.Degree() < q.Degree() {
		remainder = p
		return
	}
	r := slices.Clone(p.c)
	v := make([]T, len(p.c)-len(q.c)+1)
	lead := q.c[len(q.c)-1]
	for k := len(v) - 1; k >= 0; k-- {
		f := r[k+len(q.c)-1] / lead
		v[k] = f
		if !num.Finite(f) {
			err = ErrNonFinite
			return
		}
		for j := 0; j < len(q.c)-1; j++ {
			r[k+j] -= f * q.c[j]
		}
		r[k+len(q.c)-1] = 0
	}
	quotient, err = canonical(v)
	if err != nil {
		return
	}
	remainder, err = canonical(r[:len(q.c)-1])
	return
}

// FromRoots constructs the monic polynomial product(x-root).
func FromRoots[T Scalar](roots []T) (Polynomial[T], error) {
	if !num.AllFinite(roots) {
		return Polynomial[T]{}, ErrNonFinite
	}
	if len(roots) == math.MaxInt {
		return Polynomial[T]{}, ErrDimension
	}
	c := make([]T, len(roots)+1)
	c[0] = 1
	for k, r := range roots {
		c[k+1] = c[k]
		for i := k; i >= 1; i-- {
			c[i] = c[i-1] - r*c[i]
		}
		c[0] *= -r
		if !num.AllFinite(c[:k+2]) {
			return Polynomial[T]{}, ErrNonFinite
		}
	}
	return canonical(c)
}
