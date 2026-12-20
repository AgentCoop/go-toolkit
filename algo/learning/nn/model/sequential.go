// Package model composes layers and owns their shared resident parameters.
package model

import (
	"context"
	"errors"
	"fmt"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/loss"
	"go-toolkit/algo/learning/nn/activation"
	"go-toolkit/algo/learning/nn/initialization"
	"go-toolkit/algo/learning/nn/layer"
	"go-toolkit/algo/learning/nn/layer/linear"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/compute"
	"go-toolkit/compute/view"
	"go-toolkit/ds/matrix/dense"
)

// Layer is the shared model-independent layer contract.
type Layer = layer.Layer
type planned struct {
	layer           Layer
	out, start, end int
}

// Sequential owns a parameter store and immutable layer plan. It does not
// own the execution. Train/predict/close must not race with one another.
type Sequential struct {
	input, output int
	plans         []planned
	params        *parameter.Store
	seed          uint64
	closed        bool
	closeErr      error
}

func NewSequential(ctx context.Context, e *compute.Execution, input int, seed int64, layers ...Layer) (result *Sequential, err error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if input < 1 || len(layers) == 0 {
		return nil, learning.ErrDimension
	}
	m := &Sequential{input: input, output: input, seed: uint64(seed)}
	defer func() {
		if err != nil {
			err = errors.Join(err, m.Close())
		}
	}()
	var specs []parameter.Spec
	for i, l := range layers {
		if l == nil {
			return nil, learning.ErrInvalidOption
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		out, p, err := l.Plan(m.output)
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		if out < 1 {
			return nil, learning.ErrDimension
		}
		start := len(specs)
		for _, s := range p {
			if s.Name == "" {
				return nil, learning.ErrInvalidOption
			}
			s.Name = fmt.Sprintf("layer.%d.%s", i, s.Name)
			specs = append(specs, s)
		}
		if f, ok := l.(layer.Factory); ok {
			bound, err := f.Bind(ctx, e, m.output)
			if err != nil {
				return nil, fmt.Errorf("layer %d: %w", i, err)
			}
			if bound == nil {
				return nil, learning.ErrInvalidOption
			}
			l = bound
		}
		m.plans = append(m.plans, planned{l, out, start, len(specs)})
		m.output = out
	}
	p, err := parameter.New(ctx, e, specs, seed)
	if err != nil {
		return nil, err
	}
	m.params = p
	return m, nil
}
func (m *Sequential) InputSize() int {
	if m == nil {
		return 0
	}
	return m.input
}
func (m *Sequential) OutputSize() int {
	if m == nil {
		return 0
	}
	return m.output
}
func (m *Sequential) Parameters() *parameter.Store {
	if m == nil {
		return nil
	}
	return m.params
}
func (m *Sequential) Execution() *compute.Execution {
	if m == nil || m.closed || m.params == nil {
		return nil
	}
	return m.params.Execution()
}
func (m *Sequential) Close() error {
	if m == nil {
		return nil
	}
	if m.closed {
		return m.closeErr
	}
	m.closed = true
	for _, p := range m.plans {
		if l, ok := p.layer.(layer.Stateful); ok {
			m.closeErr = errors.Join(m.closeErr, l.Close())
		}
	}
	if m.params != nil {
		m.closeErr = errors.Join(m.closeErr, m.params.Close())
	}
	return m.closeErr
}

// Pass contains the output and leaf tensors in parameter layout order.
// It borrows the caller's tape; nothing in Pass owns numerical storage.
type Pass struct {
	Output     ad.Tensor
	Parameters []ad.Tensor
}

// Forward borrows trainable parameters into a caller-owned tape. In
// inference mode parameter leaves are constants. The caller must not modify
// parameters until all forward/backward work that uses them is complete.
func (m *Sequential) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, training bool) (Pass, error) {
	if err := check.Context(ctx); err != nil {
		return Pass{}, err
	}
	e := m.Execution()
	if e == nil {
		return Pass{}, compute.ErrClosed
	}
	te := t.Execution()
	if te == nil {
		return Pass{}, compute.ErrInvalidExecution
	}
	if te.Device() != e.Device() {
		return Pass{}, view.ErrDeviceMismatch
	}
	if err := t.Validate(ctx, x); err != nil {
		return Pass{}, err
	}
	if x.Rows() < 1 || x.Cols() != m.input {
		return Pass{}, learning.ErrDimension
	}
	layout := m.params.Layout()
	leaves := make([]ad.Tensor, len(layout))
	for i, p := range layout {
		v, err := m.params.View(i)
		if err != nil {
			return Pass{}, err
		}
		leaves[i], err = t.Borrow(ctx, p.Rows, p.Cols, v, training)
		if err != nil {
			return Pass{}, err
		}
	}
	z := x
	for i, p := range m.plans {
		out, err := p.layer.Forward(ctx, t, z, leaves[p.start:p.end:p.end], training)
		if err != nil {
			return Pass{}, fmt.Errorf("layer %d: %w", i, err)
		}
		if err = t.Validate(ctx, out); err != nil {
			return Pass{}, err
		}
		if out.Rows() != x.Rows() || out.Cols() != p.out {
			return Pass{}, learning.ErrDimension
		}
		z = out
	}
	return Pass{z, leaves}, nil
}

// Predict evaluates host input with the model's selected execution and
// explicitly returns a detached host matrix.
func (m *Sequential) Predict(ctx context.Context, x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	return m.predict(ctx, x, nil)
}

// PredictProba converts raw logits into probabilities on the model device.
// BinaryLogits returns one independent positive-class probability per
// output; CategoricalLogits normalizes each row. Use with identity output
// layers trained with the matching logits objective.
func (m *Sequential) PredictProba(ctx context.Context, x dense.Matrix[float64], objective loss.Kind) (dense.Matrix[float64], error) {
	switch objective {
	case loss.BinaryLogits:
		return m.predict(ctx, x, func(t *ad.Tape, z ad.Tensor) (ad.Tensor, error) { return t.Sigmoid(ctx, z) })
	case loss.CategoricalLogits:
		if m.OutputSize() < 2 {
			return dense.Matrix[float64]{}, learning.ErrDimension
		}
		return m.predict(ctx, x, func(t *ad.Tape, z ad.Tensor) (ad.Tensor, error) { return t.SoftmaxRows(ctx, z) })
	default:
		return dense.Matrix[float64]{}, learning.ErrInvalidOption
	}
}

// PredictClasses maps raw logits to integer class indices. Binary
// classification requires one output; ties at zero select class 1.
// Categorical ties select the smallest class index.
func (m *Sequential) PredictClasses(ctx context.Context, x dense.Matrix[float64], objective loss.Kind) ([]int, error) {
	if objective != loss.BinaryLogits && objective != loss.CategoricalLogits {
		return nil, learning.ErrInvalidOption
	}
	if objective == loss.BinaryLogits && m.OutputSize() != 1 || objective == loss.CategoricalLogits && m.OutputSize() < 2 {
		return nil, learning.ErrDimension
	}
	z, err := m.Predict(ctx, x)
	if err != nil {
		return nil, err
	}
	out := make([]int, z.Rows())
	for i := range out {
		if objective == loss.BinaryLogits {
			if z.At(i, 0) >= 0 {
				out[i] = 1
			}
			continue
		}
		for j, v := range z.Row(i) {
			if v > z.At(i, out[i]) {
				out[i] = j
			}
		}
	}
	return out, nil
}

func (m *Sequential) predict(ctx context.Context, x dense.Matrix[float64], transform func(*ad.Tape, ad.Tensor) (ad.Tensor, error)) (out dense.Matrix[float64], err error) {
	if err = check.Context(ctx); err != nil {
		return out, err
	}
	e := m.Execution()
	if e == nil {
		return out, compute.ErrClosed
	}
	if !x.Valid() || x.Cols() != m.input {
		return out, learning.ErrDimension
	}
	t, err := ad.New(ctx, e)
	if err != nil {
		return out, err
	}
	defer func() { err = errors.Join(err, t.Close()) }()
	in, err := t.Input(ctx, x.Rows(), x.Cols(), x.Data(), false)
	if err != nil {
		return out, err
	}
	p, err := m.Forward(ctx, t, in, false)
	if err != nil {
		return out, err
	}
	z := p.Output
	if transform != nil {
		z, err = transform(t, z)
		if err != nil {
			return out, err
		}
	}
	data, err := t.Values(ctx, z)
	if err != nil {
		return out, err
	}
	if err = check.Values(data); err != nil {
		return out, err
	}
	return dense.New(x.Rows(), m.output, data)
}

// MLPOptions describes widths including input and output. Hidden and Output
// are activation kinds; zero selects Identity. WeightInit defaults to He
// uniform for ReLU hidden layers and Xavier uniform elsewhere.
type MLPOptions struct {
	Widths         []int
	Hidden, Output activation.Kind
	WeightInit     initialization.Initializer
	NoBias         bool
	Seed           int64
}

func NewMLP(ctx context.Context, e *compute.Execution, o MLPOptions) (*Sequential, error) {
	if len(o.Widths) < 2 {
		return nil, learning.ErrDimension
	}
	if o.Hidden > activation.LogSoftmax || o.Output > activation.LogSoftmax {
		return nil, learning.ErrInvalidOption
	}
	layers := make([]Layer, 0, 2*(len(o.Widths)-1))
	for i, width := range o.Widths[1:] {
		act := o.Hidden
		if i == len(o.Widths)-2 {
			act = o.Output
		}
		init := o.WeightInit
		if init == nil && act == activation.ReLU {
			init = initialization.HeUniform
		}
		layers = append(layers, linear.New(width, linear.Options{WeightInit: init, NoBias: o.NoBias}))
		if act != activation.Identity {
			layers = append(layers, activation.New(act))
		}
	}
	return NewSequential(ctx, e, o.Widths[0], o.Seed, layers...)
}
