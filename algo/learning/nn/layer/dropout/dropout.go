// Package dropout supplies stateless inverted Bernoulli regularization.
package dropout

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
)

type Layer struct{ p float64 }

func New(probability float64) Layer { return Layer{probability} }
func (l Layer) Plan(in int) (int, []parameter.Spec, error) {
	if in < 1 {
		return 0, nil, learning.ErrDimension
	}
	if !(l.p >= 0 && l.p < 1) {
		return 0, nil, learning.ErrInvalidOption
	}
	return in, nil, nil
}
func (l Layer) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, p []ad.Tensor, training bool) (ad.Tensor, error) {
	if len(p) != 0 {
		return ad.Tensor{}, learning.ErrDimension
	}
	return t.Dropout(ctx, x, l.p, training)
}
