// Package sequence implements probabilistic models over ordered observations.
package sequence

import (
	"context"
	"errors"
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/probability"
	"go-toolkit/ds/matrix/dense"
)

// ErrImpossibleSequence indicates that every latent path has zero probability.
var ErrImpossibleSequence = errors.New("sequence: no possible state path")

// chain describes log potentials. Transition rows are previous states,
// columns next states. Emission rows are time steps. -Inf forbids a path.
type chain struct {
	start, end           []float64
	transition, emission dense.Matrix[float64]
}

func validLog(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 1) }
func (c chain) forward(ctx context.Context) (dense.Matrix[float64], float64, error) {
	t, k := c.emission.Rows(), c.emission.Cols()
	a, err := dense.Zeros[float64](t, k)
	if err != nil {
		return a, 0, learning.ErrDimension
	}
	tmp := make([]float64, k)
	for j := 0; j < k; j++ {
		a.Set(0, j, c.start[j]+c.emission.At(0, j))
	}
	for i := 1; i < t; i++ {
		if err := ctx.Err(); err != nil {
			return a, 0, err
		}
		for j := 0; j < k; j++ {
			for h := 0; h < k; h++ {
				tmp[h] = a.At(i-1, h) + c.transition.At(h, j)
			}
			v := probability.LogSumExp(tmp) + c.emission.At(i, j)
			if !validLog(v) {
				return a, 0, learning.ErrNonFinite
			}
			a.Set(i, j, v)
		}
	}
	for j := 0; j < k; j++ {
		tmp[j] = a.At(t-1, j) + c.end[j]
	}
	z := probability.LogSumExp(tmp)
	if !validLog(z) {
		return a, 0, learning.ErrNonFinite
	}
	return a, z, nil
}
func (c chain) backward(ctx context.Context) (dense.Matrix[float64], error) {
	t, k := c.emission.Rows(), c.emission.Cols()
	b, err := dense.Zeros[float64](t, k)
	if err != nil {
		return b, learning.ErrDimension
	}
	copy(b.Row(t-1), c.end)
	tmp := make([]float64, k)
	for i := t - 2; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return b, err
		}
		for h := 0; h < k; h++ {
			for j := 0; j < k; j++ {
				tmp[j] = c.transition.At(h, j) + c.emission.At(i+1, j) + b.At(i+1, j)
			}
			v := probability.LogSumExp(tmp)
			if !validLog(v) {
				return b, learning.ErrNonFinite
			}
			b.Set(i, h, v)
		}
	}
	return b, nil
}
func (c chain) fb(ctx context.Context) (dense.Matrix[float64], dense.Matrix[float64], float64, error) {
	var zero dense.Matrix[float64]
	a, z, err := c.forward(ctx)
	if err != nil {
		return zero, zero, 0, err
	}
	if math.IsInf(z, -1) {
		return zero, zero, z, ErrImpossibleSequence
	}
	b, err := c.backward(ctx)
	if err != nil {
		return zero, zero, 0, err
	}
	return a, b, z, nil
}
func (c chain) marginals(ctx context.Context, a, b dense.Matrix[float64]) (dense.Matrix[float64], error) {
	t, k := a.Rows(), a.Cols()
	out, err := dense.Zeros[float64](t, k)
	if err != nil {
		return out, learning.ErrDimension
	}
	for i := 0; i < t; i++ {
		if err := ctx.Err(); err != nil {
			return out, err
		}
		r := out.Row(i)
		for j := range r {
			r[j] = a.At(i, j) + b.At(i, j)
		}
		if _, err := mathx.NormalizeLogs(r); err != nil {
			return out, err
		}
	}
	return out, nil
}

// pair computes normalized adjacent-state marginals into caller scratch.
func (c chain) pair(i int, a, b dense.Matrix[float64], dst []float64) error {
	k := c.emission.Cols()
	for h := 0; h < k; h++ {
		for j := 0; j < k; j++ {
			dst[h*k+j] = a.At(i, h) + c.transition.At(h, j) + c.emission.At(i+1, j) + b.At(i+1, j)
		}
	}
	_, err := mathx.NormalizeLogs(dst)
	return err
}
func (c chain) viterbi(ctx context.Context) ([]int, float64, error) {
	t, k := c.emission.Rows(), c.emission.Cols()
	if t > math.MaxInt/k {
		return nil, 0, learning.ErrDimension
	}
	prev, next := make([]float64, k), make([]float64, k)
	back := make([]int, t*k)
	for j := range prev {
		prev[j] = c.start[j] + c.emission.At(0, j)
	}
	for i := 1; i < t; i++ {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		for j := 0; j < k; j++ {
			best, id := math.Inf(-1), 0
			for h, v := range prev {
				q := v + c.transition.At(h, j)
				if q > best {
					best, id = q, h
				}
			}
			next[j] = best + c.emission.At(i, j)
			if !validLog(next[j]) {
				return nil, 0, learning.ErrNonFinite
			}
			back[i*k+j] = id
		}
		prev, next = next, prev
	}
	best, id := math.Inf(-1), 0
	for j, v := range prev {
		q := v + c.end[j]
		if !validLog(q) {
			return nil, 0, learning.ErrNonFinite
		}
		if q > best {
			best, id = q, j
		}
	}
	if math.IsInf(best, -1) {
		return nil, best, ErrImpossibleSequence
	}
	y := make([]int, t)
	y[t-1] = id
	for i := t - 1; i > 0; i-- {
		y[i-1] = back[i*k+y[i]]
	}
	if !check.Finite(best) {
		return nil, 0, learning.ErrNonFinite
	}
	return y, best, nil
}
