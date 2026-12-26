package mathx

import (
	"context"
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/numeric/linalg/decomposition/host"
	"go-toolkit/ds/matrix/dense"
)

// Covariance computes the weighted population covariance plus ridge*I.
// Nil weights have equal mass; otherwise weights are normalized internally.
func Covariance(ctx context.Context, x dense.Matrix[float64], weights []float64, ridge float64) ([]float64, dense.Matrix[float64], *host.Cholesky, error) {
	var zero dense.Matrix[float64]
	if err := check.Context(ctx); err != nil {
		return nil, zero, nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, zero, nil, err
	}
	if weights != nil && len(weights) != x.Rows() {
		return nil, zero, nil, learning.ErrDimension
	}
	if !check.Finite(ridge) || ridge < 0 {
		return nil, zero, nil, learning.ErrInvalidOption
	}
	n, p := x.Rows(), x.Cols()
	total := float64(n)
	mx := 1.
	if weights != nil {
		mx = 0
		for _, w := range weights {
			if !check.Finite(w) || w < 0 {
				return nil, zero, nil, learning.ErrInvalidOption
			}
			mx = max(mx, w)
		}
		if mx == 0 {
			return nil, zero, nil, learning.ErrInvalidOption
		}
		total = 0
		for _, w := range weights {
			total += w / mx
		}
	}
	mass := func(i int) float64 {
		if weights == nil {
			return 1 / total
		}
		return (weights[i] / mx) / total
	}
	mean := make([]float64, p)
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, zero, nil, err
		}
		w := mass(i)
		for j, v := range x.Row(i) {
			mean[j] += w * v
		}
	}
	if err := check.Values(mean); err != nil {
		return nil, zero, nil, err
	}
	cov, err := dense.Zeros[float64](p, p)
	if err != nil {
		return nil, zero, nil, learning.ErrDimension
	}
	work := make([]float64, p)
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, zero, nil, err
		}
		w := math.Sqrt(mass(i))
		if w == 0 {
			continue
		}
		for j, v := range x.Row(i) {
			d := v - mean[j]
			if math.IsInf(d, 0) {
				work[j] = w*v - w*mean[j]
			} else {
				work[j] = w * d
			}
		}
		if err := check.Values(work); err != nil {
			return nil, zero, nil, err
		}
		for j, v := range work {
			for k := 0; k <= j; k++ {
				cov.Row(j)[k] = math.FMA(v, work[k], cov.At(j, k))
			}
		}
	}
	for j := 0; j < p; j++ {
		cov.Row(j)[j] += ridge
		for k := 0; k < j; k++ {
			cov.Set(k, j, cov.At(j, k))
		}
	}
	if err := check.Values(cov.Data()); err != nil {
		return nil, zero, nil, err
	}
	f, err := host.FactorCholesky(ctx, p, cov.Data())
	if err != nil {
		return nil, zero, nil, err
	}
	return mean, cov, f, nil
}

// Mahalanobis computes squared distance via the Cholesky factor, not an
// inverse covariance. scratch has one slot per feature.
func Mahalanobis(row, mean, scratch []float64, f *host.Cholesky) (float64, error) {
	if len(row) != len(mean) || len(row) != len(scratch) || f == nil || len(row) != f.Dimension() {
		return 0, learning.ErrDimension
	}
	for j, v := range row {
		scratch[j] = v - mean[j]
	}
	if err := f.Whiten(scratch, scratch); err != nil {
		return 0, err
	}
	norm := 0.
	for _, v := range scratch {
		norm = math.Hypot(norm, v)
	}
	v := norm * norm
	if !check.Finite(v) {
		return 0, learning.ErrNonFinite
	}
	return v, nil
}
