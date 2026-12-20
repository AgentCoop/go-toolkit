// Package linear implements dense neural-network affine transformations.
package linear

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/initialization"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
)

// Options configures W (fan-in by fan-out) and optional row bias. A nil
// WeightInit uses XavierUniform; a nil BiasInit uses zeros.
type Options struct {
	NoBias               bool
	WeightInit, BiasInit initialization.Initializer
}

// Dense is an immutable layer specification. The sequential model owns
// parameter values; this object defines only shapes and computations.
type Dense struct {
	out  int
	opts Options
}

func New(out int, opts Options) Dense { return Dense{out, opts} }

func (d Dense) Plan(in int) (int, []parameter.Spec, error) {
	if in < 1 || d.out < 1 {
		return 0, nil, learning.ErrDimension
	}
	params := []parameter.Spec{{Name: "weight", Rows: in, Cols: d.out, Init: d.opts.WeightInit}}
	if !d.opts.NoBias {
		init := d.opts.BiasInit
		if init == nil {
			init = initialization.Zeros
		}
		params = append(params, parameter.Spec{Name: "bias", Rows: 1, Cols: d.out, Init: init})
	}
	return d.out, params, nil
}
func (d Dense) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, p []ad.Tensor, _ bool) (ad.Tensor, error) {
	n := 2
	if d.opts.NoBias {
		n = 1
	}
	if len(p) != n || p[0].Rows() != x.Cols() || p[0].Cols() != d.out {
		return ad.Tensor{}, learning.ErrDimension
	}
	y, err := t.MatMul(ctx, x, p[0])
	if err != nil {
		return ad.Tensor{}, err
	}
	if d.opts.NoBias {
		return y, nil
	}
	return t.AddBias(ctx, y, p[1])
}
