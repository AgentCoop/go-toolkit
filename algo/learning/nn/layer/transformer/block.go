// Package transformer implements pre-normalized transformer blocks.
package transformer

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/initialization"
	"go-toolkit/algo/learning/nn/layer/attention"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"math"
)

type Options struct {
	Tokens, Features, Heads, Hidden int
	Causal, Rotary, RMSNorm, NoBias bool
	RotaryBase, Epsilon, Dropout    float64
	WeightInit                      initialization.Initializer
}
type Block struct{ o Options }

func New(o Options) Block { return Block{o} }

// Canonical validates block dimensions and options and resolves defaults.
func Canonical(o Options) (Options, error) {
	if o.Features < 1 || o.Tokens < 1 || o.Heads < 1 || o.Features%o.Heads != 0 || o.Tokens > math.MaxInt32/o.Features {
		return o, learning.ErrDimension
	}
	if o.Hidden == 0 {
		if o.Features > math.MaxInt32/4 {
			return o, learning.ErrDimension
		}
		o.Hidden = 4 * o.Features
	}
	if o.Hidden < 1 || o.Hidden > math.MaxInt32/o.Features || o.Tokens > math.MaxInt32/o.Hidden {
		return o, learning.ErrDimension
	}
	if o.Rotary && (o.Features/o.Heads)%2 != 0 {
		return o, learning.ErrDimension
	}
	if o.Epsilon == 0 {
		o.Epsilon = 1e-5
	}
	if o.RotaryBase == 0 {
		o.RotaryBase = 10000
	}
	if o.Epsilon <= 0 || math.IsNaN(o.Epsilon) || math.IsInf(o.Epsilon, 0) || o.Dropout < 0 || o.Dropout >= 1 || math.IsNaN(o.Dropout) || o.RotaryBase <= 1 || math.IsNaN(o.RotaryBase) || math.IsInf(o.RotaryBase, 0) {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func NormSpecs(name string, f int, rms bool) []parameter.Spec {
	p := []parameter.Spec{{Name: name + ".weight", Rows: 1, Cols: f, Init: initialization.Ones}}
	if !rms {
		p = append(p, parameter.Spec{Name: name + ".bias", Rows: 1, Cols: f, Init: initialization.Zeros})
	}
	return p
}
func (b Block) Plan(in int) (int, []parameter.Spec, error) {
	o, e := Canonical(b.o)
	if e != nil {
		return 0, nil, e
	}
	if in != o.Tokens*o.Features {
		return 0, nil, learning.ErrDimension
	}
	_, a, e := attention.New(attention.Options{Tokens: o.Tokens, Features: o.Features, Heads: o.Heads, NoBias: o.NoBias, WeightInit: o.WeightInit}).Plan(in)
	if e != nil {
		return 0, nil, e
	}
	p := NormSpecs("norm1", o.Features, o.RMSNorm)
	for _, s := range a {
		s.Name = "attention." + s.Name
		p = append(p, s)
	}
	p = append(p, NormSpecs("norm2", o.Features, o.RMSNorm)...)
	p = append(p, parameter.Spec{Name: "ffn.in.weight", Rows: o.Features, Cols: o.Hidden, Init: o.WeightInit}, parameter.Spec{Name: "ffn.out.weight", Rows: o.Hidden, Cols: o.Features, Init: o.WeightInit})
	if !o.NoBias {
		p = append(p, parameter.Spec{Name: "ffn.in.bias", Rows: 1, Cols: o.Hidden, Init: initialization.Zeros}, parameter.Spec{Name: "ffn.out.bias", Rows: 1, Cols: o.Features, Init: initialization.Zeros})
	}
	return in, p, nil
}
func Normalize[T ad.Real](ctx context.Context, t *ad.TapeOf[T], x ad.Tensor, p []ad.Tensor, eps float64, rms bool) (ad.Tensor, error) {
	n := 2
	if rms {
		n = 1
	}
	if len(p) != n {
		return ad.Tensor{}, learning.ErrDimension
	}
	y, e := t.NormalizeRows(ctx, x, eps, rms)
	if e != nil {
		return y, e
	}
	y, e = t.MulRow(ctx, y, p[0])
	if e != nil {
		return y, e
	}
	if !rms {
		return t.AddBias(ctx, y, p[1])
	}
	return y, nil
}

// GELU uses the standard differentiable tanh approximation.
func GELU[T ad.Real](ctx context.Context, t *ad.TapeOf[T], x ad.Tensor) (ad.Tensor, error) {
	a, e := t.Mul(ctx, x, x)
	if e != nil {
		return a, e
	}
	a, e = t.Mul(ctx, a, x)
	if e != nil {
		return a, e
	}
	a, e = t.Scale(ctx, a, 0.044715)
	if e != nil {
		return a, e
	}
	a, e = t.Add(ctx, a, x)
	if e != nil {
		return a, e
	}
	a, e = t.Scale(ctx, a, math.Sqrt(2/math.Pi))
	if e != nil {
		return a, e
	}
	a, e = t.Tanh(ctx, a)
	if e != nil {
		return a, e
	}
	a, e = t.AddScalar(ctx, a, 1)
	if e != nil {
		return a, e
	}
	a, e = t.Mul(ctx, a, x)
	if e != nil {
		return a, e
	}
	return t.Scale(ctx, a, .5)
}

// Rows is the shared FP64/FP32 implementation for full and cached sequences.
func Rows[T ad.Real](ctx context.Context, t *ad.TapeOf[T], x ad.Tensor, p []ad.Tensor, o Options, training bool, offset int, pastK, pastV *ad.Tensor) (out, key, value ad.Tensor, err error) {
	o.Tokens = x.Rows()
	o, e := Canonical(o)
	if e != nil {
		return out, key, value, e
	}
	if x.Cols() != o.Features || training && pastK != nil {
		return out, key, value, learning.ErrDimension
	}
	_, spec, e := New(o).Plan(x.Rows() * x.Cols())
	if e != nil {
		return out, key, value, e
	}
	if len(p) != len(spec) {
		return out, key, value, learning.ErrDimension
	}
	for i, s := range spec {
		if p[i].Rows() != s.Rows || p[i].Cols() != s.Cols {
			return out, key, value, learning.ErrDimension
		}
	}
	n, a := 2, 4
	if o.RMSNorm {
		n = 1
	}
	if o.NoBias {
		a = 2
	}
	y, e := Normalize(ctx, t, x, p[:n], o.Epsilon, o.RMSNorm)
	if e != nil {
		return out, key, value, e
	}
	y, key, value, e = attention.Rows(ctx, t, y, p[n:n+a], attention.Options{Features: o.Features, Heads: o.Heads, Causal: o.Causal, NoBias: o.NoBias}, o.Rotary, o.RotaryBase, offset, pastK, pastV)
	if e != nil {
		return out, key, value, e
	}
	if training && o.Dropout > 0 {
		y, e = t.Dropout(ctx, y, o.Dropout, true)
		if e != nil {
			return out, key, value, e
		}
	}
	x, e = t.Add(ctx, x, y)
	if e != nil {
		return out, key, value, e
	}
	y, e = Normalize(ctx, t, x, p[n+a:2*n+a], o.Epsilon, o.RMSNorm)
	if e != nil {
		return out, key, value, e
	}
	f := p[2*n+a:]
	y, e = t.MatMul(ctx, y, f[0])
	if e != nil {
		return out, key, value, e
	}
	if !o.NoBias {
		y, e = t.AddBias(ctx, y, f[2])
		if e != nil {
			return out, key, value, e
		}
	}
	y, e = GELU(ctx, t, y)
	if e != nil {
		return out, key, value, e
	}
	y, e = t.MatMul(ctx, y, f[1])
	if e != nil {
		return out, key, value, e
	}
	if !o.NoBias {
		y, e = t.AddBias(ctx, y, f[3])
		if e != nil {
			return out, key, value, e
		}
	}
	if training && o.Dropout > 0 {
		y, e = t.Dropout(ctx, y, o.Dropout, true)
		if e != nil {
			return out, key, value, e
		}
	}
	out, e = t.Add(ctx, x, y)
	return out, key, value, e
}

func (b Block) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, p []ad.Tensor, training bool) (ad.Tensor, error) {
	o, e := Canonical(b.o)
	if e != nil {
		return ad.Tensor{}, e
	}
	if x.Cols() != o.Tokens*o.Features {
		return ad.Tensor{}, learning.ErrDimension
	}
	if e = t.Validate(ctx, x); e != nil {
		return ad.Tensor{}, e
	}
	var out ad.Tensor
	for i := 0; i < x.Rows(); i++ {
		z, e := t.SliceFlat(ctx, x, i*x.Cols(), o.Tokens, o.Features)
		if e != nil {
			return ad.Tensor{}, e
		}
		z, _, _, e = Rows(ctx, t, z, p, o, training, 0, nil, nil)
		if e != nil {
			return ad.Tensor{}, e
		}
		z, e = t.Reshape(ctx, z, 1, x.Cols())
		if e != nil {
			return ad.Tensor{}, e
		}
		if i == 0 {
			out = z
		} else {
			out, e = attention.ConcatRows(ctx, t, out, z)
			if e != nil {
				return ad.Tensor{}, e
			}
		}
	}
	return out, nil
}
