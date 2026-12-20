// Package attention implements reference scaled dot-product and multi-head
// self attention. All numerical operands remain on the selected device.
package attention

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/initialization"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"math"
)

// ScaledDotProduct computes softmax(Q*K^T/sqrt(d))*V on one sequence.
// Causal mode requires aligned query and key lengths and only evaluates
// allowed prefixes (no infinities or approximate finite sentinel masks).
func ScaledDotProduct(ctx context.Context, t *ad.Tape, q, k, v ad.Tensor, causal bool) (ad.Tensor, error) {
	for _, x := range []ad.Tensor{q, k, v} {
		if err := t.Validate(ctx, x); err != nil {
			return ad.Tensor{}, err
		}
	}
	if q.Cols() != k.Cols() || k.Rows() != v.Rows() || causal && q.Rows() != k.Rows() {
		return ad.Tensor{}, learning.ErrDimension
	}
	if !causal {
		return attend(ctx, t, q, k, v)
	}
	var result ad.Tensor
	for i := 0; i < q.Rows(); i++ {
		a, err := t.SliceFlat(ctx, q, i*q.Cols(), 1, q.Cols())
		if err != nil {
			return ad.Tensor{}, err
		}
		b, err := t.SliceFlat(ctx, k, 0, i+1, k.Cols())
		if err != nil {
			return ad.Tensor{}, err
		}
		c, err := t.SliceFlat(ctx, v, 0, i+1, v.Cols())
		if err != nil {
			return ad.Tensor{}, err
		}
		z, err := attend(ctx, t, a, b, c)
		if err != nil {
			return ad.Tensor{}, err
		}
		if i == 0 {
			result = z
		} else {
			result, err = t.ConcatCols(ctx, result, z)
			if err != nil {
				return ad.Tensor{}, err
			}
		}
	}
	return t.Reshape(ctx, result, q.Rows(), v.Cols())
}
func attend(ctx context.Context, t *ad.Tape, q, k, v ad.Tensor) (ad.Tensor, error) {
	kt, err := t.Transpose(ctx, k)
	if err != nil {
		return ad.Tensor{}, err
	}
	z, err := t.MatMul(ctx, q, kt)
	if err != nil {
		return ad.Tensor{}, err
	}
	z, err = t.Scale(ctx, z, 1/math.Sqrt(float64(q.Cols())))
	if err != nil {
		return ad.Tensor{}, err
	}
	z, err = t.SoftmaxRows(ctx, z)
	if err != nil {
		return ad.Tensor{}, err
	}
	return t.MatMul(ctx, z, v)
}

type Options struct {
	Tokens, Features, Heads int
	Causal, NoBias          bool
	WeightInit              initialization.Initializer
}
type MultiHead struct{ o Options }

func New(o Options) MultiHead { return MultiHead{o} }
func product(a, b int) (int, error) {
	if a < 1 || b < 1 || a > (math.MaxInt32-1)/b {
		return 0, learning.ErrDimension
	}
	return a * b, nil
}
func (m MultiHead) Plan(in int) (int, []parameter.Spec, error) {
	o := m.o
	n, err := product(o.Tokens, o.Features)
	if err != nil || n != in || o.Heads < 1 || o.Features%o.Heads != 0 {
		return 0, nil, learning.ErrDimension
	}
	width, err := product(3, o.Features)
	if err != nil {
		return 0, nil, err
	}
	if _, err = product(width, o.Features); err != nil {
		return 0, nil, err
	}
	p := []parameter.Spec{{Name: "qkv_weight", Rows: o.Features, Cols: width, Init: o.WeightInit}, {Name: "output_weight", Rows: o.Features, Cols: o.Features, Init: o.WeightInit}}
	if !o.NoBias {
		p = append(p, parameter.Spec{Name: "qkv_bias", Rows: 1, Cols: width, Init: initialization.Zeros}, parameter.Spec{Name: "output_bias", Rows: 1, Cols: o.Features, Init: initialization.Zeros})
	}
	return in, p, nil
}
func (m MultiHead) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, p []ad.Tensor, _ bool) (ad.Tensor, error) {
	if err := t.Validate(ctx, x); err != nil {
		return ad.Tensor{}, err
	}
	_, spec, err := m.Plan(x.Cols())
	if err != nil {
		return ad.Tensor{}, err
	}
	if len(p) != len(spec) {
		return ad.Tensor{}, learning.ErrDimension
	}
	for i, s := range spec {
		if p[i].Rows() != s.Rows || p[i].Cols() != s.Cols {
			return ad.Tensor{}, learning.ErrDimension
		}
		if err = t.Validate(ctx, p[i]); err != nil {
			return ad.Tensor{}, err
		}
	}
	o := m.o
	rows, err := product(x.Rows(), o.Tokens)
	if err != nil {
		return ad.Tensor{}, err
	}
	n := o.Features
	head := n / o.Heads
	src, err := t.Reshape(ctx, x, rows, n)
	if err != nil {
		return ad.Tensor{}, err
	}
	proj, err := t.MatMul(ctx, src, p[0])
	if err != nil {
		return ad.Tensor{}, err
	}
	if !o.NoBias {
		proj, err = t.AddBias(ctx, proj, p[2])
		if err != nil {
			return ad.Tensor{}, err
		}
	}
	var all ad.Tensor
	for batch := 0; batch < x.Rows(); batch++ {
		z, err := t.SliceFlat(ctx, proj, batch*o.Tokens*3*n, o.Tokens, 3*n)
		if err != nil {
			return ad.Tensor{}, err
		}
		var merged ad.Tensor
		for h := 0; h < o.Heads; h++ {
			start, end := h*head, (h+1)*head
			q, e := t.SliceCols(ctx, z, start, end)
			if e != nil {
				return ad.Tensor{}, e
			}
			k, e := t.SliceCols(ctx, z, n+start, n+end)
			if e != nil {
				return ad.Tensor{}, e
			}
			v, e := t.SliceCols(ctx, z, 2*n+start, 2*n+end)
			if e != nil {
				return ad.Tensor{}, e
			}
			out, e := ScaledDotProduct(ctx, t, q, k, v, o.Causal)
			if e != nil {
				return ad.Tensor{}, e
			}
			if h == 0 {
				merged = out
			} else {
				merged, e = t.ConcatCols(ctx, merged, out)
				if e != nil {
					return ad.Tensor{}, e
				}
			}
		}
		merged, err = t.Reshape(ctx, merged, 1, o.Tokens*n)
		if err != nil {
			return ad.Tensor{}, err
		}
		if batch == 0 {
			all = merged
		} else {
			all, err = t.ConcatCols(ctx, all, merged)
			if err != nil {
				return ad.Tensor{}, err
			}
		}
	}
	all, err = t.Reshape(ctx, all, rows, n)
	if err != nil {
		return ad.Tensor{}, err
	}
	all, err = t.MatMul(ctx, all, p[1])
	if err != nil {
		return ad.Tensor{}, err
	}
	if !o.NoBias {
		all, err = t.AddBias(ctx, all, p[3])
		if err != nil {
			return ad.Tensor{}, err
		}
	}
	return t.Reshape(ctx, all, x.Rows(), x.Cols())
}
