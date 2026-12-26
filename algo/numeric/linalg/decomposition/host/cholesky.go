package host

import (
	"context"
	"errors"
	"math"
	"slices"

	"go-toolkit/algo/numeric/internal/num"
)

var ErrNotPositiveDefinite = errors.New("host decomposition: matrix is not symmetric positive definite")

// Cholesky stores the immutable real lower factor L such that A=L*L^T.
type Cholesky struct {
	n      int
	lower  []float64
	logDet float64
}

func (f *Cholesky) Dimension() int {
	if f == nil {
		return 0
	}
	return f.n
}
func (f *Cholesky) Lower() []float64 {
	if f == nil {
		return nil
	}
	return slices.Clone(f.lower)
}
func (f *Cholesky) LogDet() float64 {
	if f == nil {
		return 0
	}
	return f.logDet
}

// FactorCholesky copies a finite symmetric row-major real matrix. Symmetry
// is checked exactly; the caller explicitly supplies any regularization.
func FactorCholesky(ctx context.Context, n int, a []float64) (*Cholesky, error) {
	if ctx == nil || n < 1 || n > math.MaxInt/n || len(a) != n*n {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !num.AllFinite(a) {
		return nil, ErrNonFinite
	}
	l := make([]float64, n*n)
	det := 0.
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for j := 0; j <= i; j++ {
			if a[i*n+j] != a[j*n+i] {
				return nil, ErrNotPositiveDefinite
			}
			v := a[i*n+j]
			for k := 0; k < j; k++ {
				v = math.FMA(-l[i*n+k], l[j*n+k], v)
			}
			if !num.FiniteReal(v) {
				return nil, ErrNonFinite
			}
			if j == i {
				if v <= 0 {
					return nil, ErrNotPositiveDefinite
				}
				v = math.Sqrt(v)
				det += 2 * math.Log(v)
			} else {
				v /= l[j*n+j]
			}
			if !num.FiniteReal(v) {
				return nil, ErrNonFinite
			}
			l[i*n+j] = v
		}
	}
	if !num.FiniteReal(det) {
		return nil, ErrNonFinite
	}
	return &Cholesky{n, l, det}, nil
}

// Whiten solves L*dst=src using caller-owned scratch. dst and src may be
// identical, but must not partially overlap. The factor is not mutated.
func (f *Cholesky) Whiten(dst, src []float64) error {
	if f == nil || f.n == 0 || len(dst) != f.n || len(src) != f.n {
		return ErrDimension
	}
	if !num.AllFinite(src) {
		return ErrNonFinite
	}
	n := f.n
	for i, v := range src {
		for j := 0; j < i; j++ {
			v = math.FMA(-f.lower[i*n+j], dst[j], v)
		}
		v /= f.lower[i*n+i]
		if !num.FiniteReal(v) {
			return ErrNonFinite
		}
		dst[i] = v
	}
	return nil
}

// Solve solves A*x=b without modifying b.
func (f *Cholesky) Solve(ctx context.Context, b []float64) ([]float64, error) {
	if ctx == nil || f == nil || f.n == 0 || len(b) != f.n {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	x := make([]float64, f.n)
	if err := f.Whiten(x, b); err != nil {
		return nil, err
	}
	for i := f.n - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		v := x[i]
		for j := i + 1; j < f.n; j++ {
			v = math.FMA(-f.lower[j*f.n+i], x[j], v)
		}
		x[i] = v / f.lower[i*f.n+i]
		if !num.FiniteReal(x[i]) {
			return nil, ErrNonFinite
		}
	}
	return x, nil
}
