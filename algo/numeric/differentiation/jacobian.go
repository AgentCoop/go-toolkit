// Package differentiation implements numerical derivative approximations.
package differentiation

import (
	"context"
	"errors"
	"math"
	"slices"
)

var (
	ErrDimension = errors.New("differentiation: invalid dimensions or function")
	ErrNonFinite = errors.New("differentiation: nonfinite value or derivative")
)

// Function evaluates a vector function. It must not mutate x or retain the
// work slices and must fill every entry of out.
type Function func(ctx context.Context, x, out []float64) error

// JacobianWorkspace reuses perturbation buffers. Its zero value is usable.
// A workspace must not be used concurrently.
type JacobianWorkspace struct{ x, values []float64 }

// Forward computes an m-by-n row-major finite-difference Jacobian using the
// supplied f(x) and n additional evaluations. dst must not overlap x or fx.
// The perturbation is sqrt(machine epsilon)*max(1,abs(x[j])) and uses the
// actual representable difference; x and fx remain unchanged.
func (w *JacobianWorkspace) Forward(ctx context.Context, f Function, x, fx, dst []float64) error {
	n, m := len(x), len(fx)
	if ctx == nil || f == nil || n == 0 || m == 0 || n > math.MaxInt/m || len(dst) != m*n {
		return ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	for _, v := range x {
		if !finite(v) {
			return ErrNonFinite
		}
	}
	for _, v := range fx {
		if !finite(v) {
			return ErrNonFinite
		}
	}
	w.x = slices.Grow(w.x[:0], n)[:n]
	copy(w.x, x)
	w.values = slices.Grow(w.values[:0], m)[:m]
	const sqrtEps = 1.4901161193847656e-8
	for j, v := range x {
		if err := ctx.Err(); err != nil {
			return err
		}
		d := sqrtEps * max(1, math.Abs(v))
		p := v + d
		if !finite(p) {
			p = v - d
		}
		if p == v {
			p = math.Nextafter(v, math.Inf(1))
		}
		if !finite(p) || p == v {
			return ErrNonFinite
		}
		w.x[j] = p
		for i := range w.values {
			w.values[i] = math.NaN()
		}
		err := f(ctx, w.x, w.values)
		w.x[j] = v
		if err != nil {
			return err
		}
		if err = ctx.Err(); err != nil {
			return err
		}
		for i, fv := range w.values {
			q := (fv - fx[i]) / (p - v)
			if !finite(q) {
				return ErrNonFinite
			}
			dst[i*n+j] = q
		}
	}
	return nil
}
func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
