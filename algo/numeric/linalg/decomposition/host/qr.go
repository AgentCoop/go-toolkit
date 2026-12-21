// Package host contains native Go dense factorizations independent of compute.
package host

import (
	"context"
	"errors"
	"math"
	"slices"

	"go-toolkit/algo/numeric/internal/num"
)

type Scalar interface{ float64 | complex128 }

var (
	ErrDimension     = errors.New("host decomposition: invalid dimensions or tolerance")
	ErrNonFinite     = errors.New("host decomposition: nonfinite input or result")
	ErrRankDeficient = errors.New("host decomposition: rank deficient")
)

// QR is an immutable column-pivoted Householder factorization A*P=Q*R.
// Rank is estimated from leading diagonal magnitudes relative to R[0,0].
type QR[T Scalar] struct {
	m, n, rank int
	a          []T
	tau        []float64
	perm       []int
}

func (q *QR[T]) Rank() int          { return q.rank }
func (q *QR[T]) Permutation() []int { return slices.Clone(q.perm) }

func divReal[T Scalar](v T, d float64) T {
	if c, ok := any(v).(complex128); ok {
		return any(complex(real(c)/d, imag(c)/d)).(T)
	}
	return any(num.Real(v) / d).(T)
}

// FactorQR copies a row-major m-by-n matrix. rcond=0 selects machine
// epsilon times max(m,n). Both over- and underdetermined systems are supported.
func FactorQR[T Scalar](ctx context.Context, m, n int, a []T, rcond float64) (*QR[T], error) {
	if ctx == nil || m < 1 || n < 1 || m > math.MaxInt/n || len(a) != m*n || !num.FiniteReal(rcond) || rcond < 0 || rcond >= 1 {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !num.AllFinite(a) {
		return nil, ErrNonFinite
	}
	if rcond == 0 {
		rcond = math.Nextafter(1, 2) - 1
		rcond *= float64(max(m, n))
	}
	kmax := min(m, n)
	q := &QR[T]{m: m, n: n, a: slices.Clone(a), tau: make([]float64, kmax), perm: make([]int, n)}
	for i := range q.perm {
		q.perm[i] = i
	}
	for k := 0; k < kmax; k++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		pivot, norm := k, 0.0
		for j := k; j < n; j++ {
			v := 0.0
			for i := k; i < m; i++ {
				v = math.Hypot(v, num.Abs(q.a[i*n+j]))
			}
			if !num.FiniteReal(v) {
				return nil, ErrNonFinite
			}
			if v > norm {
				pivot, norm = j, v
			}
		}
		if norm == 0 {
			break
		}
		if pivot != k {
			for i := 0; i < m; i++ {
				q.a[i*n+k], q.a[i*n+pivot] = q.a[i*n+pivot], q.a[i*n+k]
			}
			q.perm[k], q.perm[pivot] = q.perm[pivot], q.perm[k]
		}
		x := q.a[k*n+k]
		abs := num.Abs(x)
		phase := num.FromReal[T](1)
		if abs != 0 {
			phase = divReal(x, abs)
		}
		den := divReal(x, norm) + phase
		tau := 1 + abs/norm
		for i := k + 1; i < m; i++ {
			q.a[i*n+k] = divReal(q.a[i*n+k], norm) / den
		}
		q.a[k*n+k] = -phase * num.FromReal[T](norm)
		q.tau[k] = tau
		for j := k + 1; j < n; j++ {
			dot := q.a[k*n+j]
			for i := k + 1; i < m; i++ {
				dot += num.Conj(q.a[i*n+k]) * q.a[i*n+j]
			}
			dot *= num.FromReal[T](tau)
			q.a[k*n+j] -= dot
			for i := k + 1; i < m; i++ {
				q.a[i*n+j] -= q.a[i*n+k] * dot
			}
		}
	}
	if !num.AllFinite(q.a) {
		return nil, ErrNonFinite
	}
	top := num.Abs(q.a[0])
	if top > 0 {
		for k := 0; k < kmax; k++ {
			if num.Abs(q.a[k*n+k])/top <= rcond {
				break
			}
			q.rank++
		}
	}
	return q, nil
}

func (q *QR[T]) reflect(k int, x []T) {
	if q.tau[k] == 0 {
		return
	}
	dot := x[k]
	for i := k + 1; i < q.m; i++ {
		dot += num.Conj(q.a[i*q.n+k]) * x[i]
	}
	dot *= num.FromReal[T](q.tau[k])
	x[k] -= dot
	for i := k + 1; i < q.m; i++ {
		x[i] -= q.a[i*q.n+k] * dot
	}
}

// Solve computes a minimum-Euclidean-norm least-squares solution, for the
// rank selected by FactorQR. A second QR on the conjugate transpose of the
// leading R block handles rank deficiency without forming normal equations.
func (q *QR[T]) Solve(ctx context.Context, b []T) ([]T, error) {
	if q == nil || ctx == nil || len(b) != q.m {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !num.AllFinite(b) {
		return nil, ErrNonFinite
	}
	y := slices.Clone(b)
	r := q.rank
	for k := 0; k < r; k++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		q.reflect(k, y)
	}
	z := make([]T, q.n)
	if r == q.n {
		for i := r - 1; i >= 0; i-- {
			v := y[i]
			for j := i + 1; j < r; j++ {
				v -= q.a[i*q.n+j] * z[j]
			}
			z[i] = v / q.a[i*q.n+i]
		}
	} else if r > 0 {
		rh := make([]T, q.n*r)
		for i := 0; i < r; i++ {
			for j := i; j < q.n; j++ {
				rh[j*r+i] = num.Conj(q.a[i*q.n+j])
			}
		}
		// This block has already passed the rank test. Use a very small positive
		// threshold so a second, differently scaled pivot test does not truncate it.
		s, err := FactorQR(ctx, q.n, r, rh, math.SmallestNonzeroFloat64)
		if err != nil {
			return nil, err
		}
		if s.rank != r {
			return nil, ErrRankDeficient
		}
		for i := 0; i < r; i++ {
			v := y[s.perm[i]]
			for j := 0; j < i; j++ {
				v -= num.Conj(s.a[j*r+i]) * z[j]
			}
			z[i] = v / num.Conj(s.a[i*r+i])
		}
		for k := r - 1; k >= 0; k-- {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			s.reflect(k, z)
		}
	}
	if !num.AllFinite(z) {
		return nil, ErrNonFinite
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	x := make([]T, q.n)
	for i, j := range q.perm {
		x[j] = z[i]
	}
	return x, nil
}
