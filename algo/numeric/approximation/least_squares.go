// Package approximation implements numerical fitting on host data.
package approximation

import (
	"context"
	"errors"
	"math"

	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/decomposition/host"
)

type Scalar interface{ float64 | complex128 }

var (
	ErrInvalidOptions = errors.New("approximation: invalid data or options")
	ErrNonFinite      = host.ErrNonFinite
	ErrRankDeficient  = host.ErrRankDeficient
)

// Options defines weighted and ridge-regularized least squares.
// Weights are nonnegative (nil means all ones). Ridge is the coefficient
// of ||x||², applied to all coefficients including an intercept.
type Options struct {
	Weights         []float64
	Ridge, RCond    float64
	RequireFullRank bool
}
type Result[T Scalar] struct {
	Coefficients                       []T
	Rank                               int // numerical rank of the augmented, weighted design matrix
	ResidualNorm, WeightedResidualNorm float64
}

// LeastSquares minimizes sum_i weights[i]*|A_i*x-b_i|²+Ridge*||x||².
// A is m-by-n row major. Inputs are never modified. QR avoids squaring the
// condition number; nonunique solutions use the minimum Euclidean norm.
func LeastSquares[T Scalar](ctx context.Context, m, n int, a, b []T, o Options) (Result[T], error) {
	var out Result[T]
	if ctx == nil || m < 1 || n < 1 || m > math.MaxInt/n || len(a) != m*n || len(b) != m || !num.FiniteReal(o.Ridge) || o.Ridge < 0 || o.Weights != nil && len(o.Weights) != m {
		return out, ErrInvalidOptions
	}
	if err := ctx.Err(); err != nil {
		return out, err
	}
	if !num.AllFinite(a) || !num.AllFinite(b) {
		return out, ErrNonFinite
	}
	rows := m
	if o.Ridge > 0 {
		if m > math.MaxInt-n || (m+n) > math.MaxInt/n {
			return out, ErrInvalidOptions
		}
		rows += n
	}
	aa, bb := a, b
	if o.Weights != nil || o.Ridge > 0 {
		aa = make([]T, rows*n)
		bb = make([]T, rows)
		for i := 0; i < m; i++ {
			if err := ctx.Err(); err != nil {
				return out, err
			}
			w := 1.0
			if o.Weights != nil {
				w = o.Weights[i]
			}
			if !num.FiniteReal(w) || w < 0 {
				return out, ErrInvalidOptions
			}
			s := num.FromReal[T](math.Sqrt(w))
			for j := 0; j < n; j++ {
				aa[i*n+j] = s * a[i*n+j]
			}
			bb[i] = s * b[i]
		}
		if o.Ridge > 0 {
			s := num.FromReal[T](math.Sqrt(o.Ridge))
			for i := 0; i < n; i++ {
				aa[(m+i)*n+i] = s
			}
		}
	}
	q, err := host.FactorQR(ctx, rows, n, aa, o.RCond)
	if err != nil {
		return out, err
	}
	out.Rank = q.Rank()
	if o.RequireFullRank && out.Rank < n {
		return out, ErrRankDeficient
	}
	out.Coefficients, err = q.Solve(ctx, bb)
	if err != nil {
		return out, err
	}
	for i := 0; i < m; i++ {
		if err := ctx.Err(); err != nil {
			return out, err
		}
		v := -b[i]
		for j, c := range out.Coefficients {
			v += a[i*n+j] * c
		}
		d := num.Abs(v)
		w := 1.0
		if o.Weights != nil {
			w = o.Weights[i]
		}
		out.ResidualNorm = math.Hypot(out.ResidualNorm, d)
		out.WeightedResidualNorm = math.Hypot(out.WeightedResidualNorm, d*math.Sqrt(w))
	}
	if !num.FiniteReal(out.ResidualNorm) || !num.FiniteReal(out.WeightedResidualNorm) {
		return out, ErrNonFinite
	}
	return out, nil
}
