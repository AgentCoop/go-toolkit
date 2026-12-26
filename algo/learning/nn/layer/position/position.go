// Package position provides differentiable positional representations.
package position

import (
	"context"
	"go-toolkit/algo/learning"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"math"
)

// Kind selects how a transformer represents sequence positions.
type Kind uint8

const (
	Sinusoidal Kind = iota
	Learned
	Rotary
	None
)

// Encoding returns a fixed sinusoidal matrix, starting at an absolute position.
func Encoding[T ad.Real](ctx context.Context, t *ad.TapeOf[T], tokens, features, offset int) (ad.Tensor, error) {
	if tokens < 1 || features < 1 || tokens > math.MaxInt32/features || offset < 0 || offset > math.MaxInt-tokens {
		return ad.Tensor{}, learning.ErrDimension
	}
	data := make([]T, tokens*features)
	for i := 0; i < tokens; i++ {
		for j := 0; j < features; j++ {
			angle := float64(offset+i) / math.Pow(10000, float64(j-j%2)/float64(features))
			v := math.Sin(angle)
			if j%2 == 1 {
				v = math.Cos(angle)
			}
			data[i*features+j] = T(v)
		}
	}
	return t.Input(ctx, tokens, features, data, false)
}

// Rotate applies adjacent-pair rotary embeddings independently within each head.
// Gradients flow through both rotated components of x.
func Rotate[T ad.Real](ctx context.Context, t *ad.TapeOf[T], x ad.Tensor, heads, offset int, base float64) (ad.Tensor, error) {
	if err := t.Validate(ctx, x); err != nil {
		return ad.Tensor{}, err
	}
	n, f := x.Rows(), x.Cols()
	if heads < 1 || f%heads != 0 || (f/heads)%2 != 0 || offset < 0 || offset > math.MaxInt-n || n > math.MaxInt32/f {
		return ad.Tensor{}, learning.ErrDimension
	}
	if base == 0 {
		base = 10000
	}
	if base <= 1 || math.IsNaN(base) || math.IsInf(base, 0) {
		return ad.Tensor{}, learning.ErrInvalidOption
	}
	d := f / heads
	c, s := make([]T, n*f), make([]T, n*f)
	idx := make([]int32, n*f)
	for i := 0; i < n; i++ {
		for j := 0; j < f; j++ {
			angle := float64(offset+i) / math.Pow(base, float64((j%d)/2*2)/float64(d))
			sn, cs := math.Sincos(angle)
			if j%2 == 0 {
				sn = -sn
			}
			at := i*f + j
			c[at] = T(cs)
			s[at] = T(sn)
			idx[at] = int32(i*f + (j ^ 1))
		}
	}
	a, err := t.Input(ctx, n, f, c, false)
	if err != nil {
		return ad.Tensor{}, err
	}
	b, err := t.Input(ctx, n, f, s, false)
	if err != nil {
		return ad.Tensor{}, err
	}
	y, err := t.Remap(ctx, x, n, f, idx)
	if err != nil {
		return ad.Tensor{}, err
	}
	a, err = t.Mul(ctx, x, a)
	if err != nil {
		return ad.Tensor{}, err
	}
	b, err = t.Mul(ctx, y, b)
	if err != nil {
		return ad.Tensor{}, err
	}
	return t.Add(ctx, a, b)
}
