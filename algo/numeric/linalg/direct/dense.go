// Package direct provides direct linear system algorithms for host data.
package direct

import (
	"context"
	"errors"
	"math"
)

var (
	ErrDimension = errors.New("direct: invalid matrix or vector dimension")
	ErrSingular  = errors.New("direct: singular matrix")
	ErrNonFinite = errors.New("direct: nonfinite input or intermediate")
)

// LinearSolveFunc solves A*x=b in place. A is an n-by-n row-major matrix;
// b has n entries and receives x on success. A and b may be overwritten,
// including on failure. They must not overlap. Callers may supply an
// alternative implementation backed by an optimized/sparse solver.
type LinearSolveFunc func(ctx context.Context, n int, a, b []float64) error

// SolveInPlace solves a dense float64 system using Gaussian elimination with
// partial pivoting. It uses O(n^3) arithmetic and O(1) auxiliary storage,
// rejects exact zero pivots, and does not estimate the condition number.
func SolveInPlace(ctx context.Context, n int, a, b []float64) error {
	if ctx == nil || n < 1 || n > math.MaxInt/n || len(a) != n*n || len(b) != n {
		return ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	for _, v := range a {
		if !finite(v) {
			return ErrNonFinite
		}
	}
	for _, v := range b {
		if !finite(v) {
			return ErrNonFinite
		}
	}
	for k := 0; k < n; k++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		pivot := k
		for i := k + 1; i < n; i++ {
			if math.Abs(a[i*n+k]) > math.Abs(a[pivot*n+k]) {
				pivot = i
			}
		}
		if a[pivot*n+k] == 0 {
			return ErrSingular
		}
		if pivot != k {
			for j := k; j < n; j++ {
				a[k*n+j], a[pivot*n+j] = a[pivot*n+j], a[k*n+j]
			}
			b[k], b[pivot] = b[pivot], b[k]
		}
		for i := k + 1; i < n; i++ {
			if i%64 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			f := a[i*n+k] / a[k*n+k]
			a[i*n+k] = 0
			for j := k + 1; j < n; j++ {
				a[i*n+j] -= f * a[k*n+j]
				if !finite(a[i*n+j]) {
					return ErrNonFinite
				}
			}
			b[i] -= f * b[k]
			if !finite(b[i]) {
				return ErrNonFinite
			}
		}
	}
	for i := n - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return err
		}
		for j := i + 1; j < n; j++ {
			b[i] -= a[i*n+j] * b[j]
		}
		b[i] /= a[i*n+i]
		if !finite(b[i]) {
			return ErrNonFinite
		}
	}
	return nil
}
func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
