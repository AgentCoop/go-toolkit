// Package recurrent implements fixed-length, batch-first recurrent layers.
// Each sample is a flattened [steps,features] sequence. Hidden (and cell)
// state starts at zero per sample; gradients are full backpropagation through time.
package recurrent

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/initialization"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"math"
)

type Kind uint8

const (
	RNN Kind = iota
	GRU
	LSTM
)

type Options struct {
	Steps, InputSize, HiddenSize int
	ReturnSequences, NoBias      bool
	WeightInit, RecurrentInit    initialization.Initializer
}
type Layer struct {
	kind Kind
	o    Options
}

func New(kind Kind, o Options) Layer { return Layer{kind, o} }
func (l Layer) gates() int {
	switch l.kind {
	case RNN:
		return 1
	case GRU:
		return 3
	case LSTM:
		return 4
	}
	return 0
}
func product(a, b int) (int, error) {
	if a < 1 || b < 1 || a > (math.MaxInt32-1)/b {
		return 0, learning.ErrDimension
	}
	return a * b, nil
}
func (l Layer) Plan(in int) (int, []parameter.Spec, error) {
	o := l.o
	n, err := product(o.Steps, o.InputSize)
	if err != nil || n != in {
		return 0, nil, learning.ErrDimension
	}
	gates := l.gates()
	if gates == 0 {
		return 0, nil, learning.ErrInvalidOption
	}
	width, err := product(o.HiddenSize, gates)
	if err != nil {
		return 0, nil, err
	}
	if _, err = product(width, o.InputSize); err != nil {
		return 0, nil, err
	}
	if _, err = product(width, o.HiddenSize); err != nil {
		return 0, nil, err
	}
	out := o.HiddenSize
	if o.ReturnSequences {
		out, err = product(o.Steps, o.HiddenSize)
		if err != nil {
			return 0, nil, err
		}
	}
	p := []parameter.Spec{{Name: "input_weight", Rows: o.InputSize, Cols: width, Init: o.WeightInit}, {Name: "recurrent_weight", Rows: o.HiddenSize, Cols: width, Init: o.RecurrentInit}}
	if !o.NoBias {
		p = append(p, parameter.Spec{Name: "bias", Rows: 1, Cols: width, Init: initialization.Zeros})
	}
	return out, p, nil
}
func (l Layer) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, p []ad.Tensor, _ bool) (ad.Tensor, error) {
	if err := t.Validate(ctx, x); err != nil {
		return ad.Tensor{}, err
	}
	out, spec, err := l.Plan(x.Cols())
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
	o := l.o
	rows, err := product(x.Rows(), o.Steps)
	if err != nil {
		return ad.Tensor{}, err
	}
	width := spec[0].Cols
	proj, err := t.Reshape(ctx, x, rows, o.InputSize)
	if err != nil {
		return ad.Tensor{}, err
	}
	proj, err = t.MatMul(ctx, proj, p[0])
	if err != nil {
		return ad.Tensor{}, err
	}
	if !o.NoBias {
		proj, err = t.AddBias(ctx, proj, p[2])
		if err != nil {
			return ad.Tensor{}, err
		}
	}
	seqWidth, err := product(o.Steps, width)
	if err != nil {
		return ad.Tensor{}, err
	}
	proj, err = t.Reshape(ctx, proj, x.Rows(), seqWidth)
	if err != nil {
		return ad.Tensor{}, err
	}
	h, err := t.Constant(ctx, x.Rows(), o.HiddenSize, 0)
	if err != nil {
		return ad.Tensor{}, err
	}
	var cell, series ad.Tensor
	if l.kind == LSTM {
		cell, err = t.Constant(ctx, x.Rows(), o.HiddenSize, 0)
		if err != nil {
			return ad.Tensor{}, err
		}
	}
	for step := 0; step < o.Steps; step++ {
		if err = ctx.Err(); err != nil {
			return ad.Tensor{}, err
		}
		a, e := t.SliceCols(ctx, proj, step*width, (step+1)*width)
		if e != nil {
			return ad.Tensor{}, e
		}
		b, e := t.MatMul(ctx, h, p[1])
		if e != nil {
			return ad.Tensor{}, e
		}
		switch l.kind {
		case RNN:
			h, e = t.Add(ctx, a, b)
			if e == nil {
				h, e = t.Tanh(ctx, h)
			}
		case GRU:
			h, e = gru(ctx, t, a, b, h, o.HiddenSize)
		case LSTM:
			h, cell, e = lstm(ctx, t, a, b, cell, o.HiddenSize)
		}
		if e != nil {
			return ad.Tensor{}, e
		}
		if o.ReturnSequences {
			if step == 0 {
				series = h
			} else {
				series, err = t.ConcatCols(ctx, series, h)
				if err != nil {
					return ad.Tensor{}, err
				}
			}
		}
	}
	if o.ReturnSequences {
		return t.Reshape(ctx, series, x.Rows(), out)
	}
	return h, nil
}

// GRU uses reset-after recurrent projection and gate order update, reset, candidate.
// The candidate's input bias is included in a; no separate recurrent bias.
func gru(ctx context.Context, t *ad.Tape, a, b, h ad.Tensor, n int) (ad.Tensor, error) {
	a0, err := t.SliceCols(ctx, a, 0, n)
	if err != nil {
		return ad.Tensor{}, err
	}
	b0, err := t.SliceCols(ctx, b, 0, n)
	if err != nil {
		return ad.Tensor{}, err
	}
	z, err := t.Add(ctx, a0, b0)
	if err != nil {
		return ad.Tensor{}, err
	}
	z, err = t.Sigmoid(ctx, z)
	if err != nil {
		return ad.Tensor{}, err
	}
	a1, err := t.SliceCols(ctx, a, n, 2*n)
	if err != nil {
		return ad.Tensor{}, err
	}
	b1, err := t.SliceCols(ctx, b, n, 2*n)
	if err != nil {
		return ad.Tensor{}, err
	}
	r, err := t.Add(ctx, a1, b1)
	if err != nil {
		return ad.Tensor{}, err
	}
	r, err = t.Sigmoid(ctx, r)
	if err != nil {
		return ad.Tensor{}, err
	}
	a2, err := t.SliceCols(ctx, a, 2*n, 3*n)
	if err != nil {
		return ad.Tensor{}, err
	}
	b2, err := t.SliceCols(ctx, b, 2*n, 3*n)
	if err != nil {
		return ad.Tensor{}, err
	}
	candidate, err := t.Mul(ctx, r, b2)
	if err != nil {
		return ad.Tensor{}, err
	}
	candidate, err = t.Add(ctx, a2, candidate)
	if err != nil {
		return ad.Tensor{}, err
	}
	candidate, err = t.Tanh(ctx, candidate)
	if err != nil {
		return ad.Tensor{}, err
	}
	// h'=candidate + z*(h-candidate)
	delta, err := t.Sub(ctx, h, candidate)
	if err != nil {
		return ad.Tensor{}, err
	}
	delta, err = t.Mul(ctx, z, delta)
	if err != nil {
		return ad.Tensor{}, err
	}
	return t.Add(ctx, candidate, delta)
}

// LSTM gate order is input, forget, candidate, output.
func lstm(ctx context.Context, t *ad.Tape, a, b, cell ad.Tensor, n int) (ad.Tensor, ad.Tensor, error) {
	var zero ad.Tensor
	z, err := t.Add(ctx, a, b)
	if err != nil {
		return zero, zero, err
	}
	var g [4]ad.Tensor
	for i := range g {
		g[i], err = t.SliceCols(ctx, z, i*n, (i+1)*n)
		if err != nil {
			return zero, zero, err
		}
		if i == 2 {
			g[i], err = t.Tanh(ctx, g[i])
		} else {
			g[i], err = t.Sigmoid(ctx, g[i])
		}
		if err != nil {
			return zero, zero, err
		}
	}
	old, err := t.Mul(ctx, g[1], cell)
	if err != nil {
		return zero, zero, err
	}
	next, err := t.Mul(ctx, g[0], g[2])
	if err != nil {
		return zero, zero, err
	}
	next, err = t.Add(ctx, old, next)
	if err != nil {
		return zero, zero, err
	}
	h, err := t.Tanh(ctx, next)
	if err != nil {
		return zero, zero, err
	}
	h, err = t.Mul(ctx, h, g[3])
	return h, next, err
}
