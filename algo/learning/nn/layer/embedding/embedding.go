// Package embedding provides differentiable lookup of a resident embedding table.
// Integer token IDs are explicit host metadata, not differentiable floats.
package embedding

import (
	"context"
	"go-toolkit/algo/learning"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"math"
)

// Lookup returns one flattened [tokens,features] row per sample. Repeated
// token IDs accumulate gradients into the same row of weights.
func Lookup(ctx context.Context, t *ad.Tape, weights ad.Tensor, ids []int, batch, tokens int) (ad.Tensor, error) {
	if err := t.Validate(ctx, weights); err != nil {
		return ad.Tensor{}, err
	}
	if batch < 1 || tokens < 1 || batch > math.MaxInt32/tokens || len(ids) != batch*tokens || len(ids) > math.MaxInt32/weights.Cols() || weights.Rows() >= math.MaxInt32/weights.Cols() {
		return ad.Tensor{}, learning.ErrDimension
	}
	m := make([]int32, len(ids)*weights.Cols())
	for i, id := range ids {
		if id < 0 || id >= weights.Rows() {
			return ad.Tensor{}, learning.ErrDimension
		}
		for j := 0; j < weights.Cols(); j++ {
			m[i*weights.Cols()+j] = int32(id*weights.Cols() + j)
		}
	}
	return t.Remap(ctx, weights, batch, tokens*weights.Cols(), m)
}
