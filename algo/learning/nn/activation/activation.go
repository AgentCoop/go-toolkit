// Package activation exposes stateless differentiable neural-network layers.
package activation

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/numeric/differentiation/autodiff/rule"
)

type Kind uint8

const (
	Identity Kind = iota
	ReLU
	Sigmoid
	Tanh
	Softplus
	SiLU
	Softmax
	LogSoftmax
)

type Layer struct{ kind Kind }

func New(kind Kind) Layer { return Layer{kind} }
func (l Layer) Plan(in int) (int, []parameter.Spec, error) {
	if in < 1 {
		return 0, nil, learning.ErrDimension
	}
	if l.kind > LogSoftmax {
		return 0, nil, learning.ErrInvalidOption
	}
	return in, nil, nil
}
func (l Layer) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, p []ad.Tensor, _ bool) (ad.Tensor, error) {
	if len(p) != 0 {
		return ad.Tensor{}, learning.ErrDimension
	}
	switch l.kind {
	case Identity:
		return x, t.Validate(ctx, x)
	case ReLU:
		return t.ReLU(ctx, x)
	case Sigmoid:
		return t.Sigmoid(ctx, x)
	case Tanh:
		return t.Tanh(ctx, x)
	case Softplus:
		return t.Unary(ctx, rule.Softplus, x, 0)
	case SiLU:
		v, err := t.Sigmoid(ctx, x)
		if err != nil {
			return ad.Tensor{}, err
		}
		return t.Mul(ctx, x, v)
	case LogSoftmax:
		return t.LogSoftmaxRows(ctx, x)
	case Softmax:
		return t.SoftmaxRows(ctx, x)
	default:
		return ad.Tensor{}, learning.ErrInvalidOption
	}
}
