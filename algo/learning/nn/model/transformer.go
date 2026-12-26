package model

import (
	"context"
	"errors"
	"fmt"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/nn/initialization"
	"go-toolkit/algo/learning/nn/layer/attention"
	"go-toolkit/algo/learning/nn/layer/position"
	"go-toolkit/algo/learning/nn/layer/transformer"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/compute"
	"go-toolkit/compute/view"
	"math"
)

// TransformerOptions describes an encoder-only or causal decoder-only network.
// Input is token IDs; output rows are token logits in batch-major order.
// The zero positional kind is fixed sinusoidal encoding.
type TransformerOptions struct {
	Vocabulary, MaxTokens, Features, Heads, Hidden, Layers int
	Causal, RMSNorm, NoBias, TieEmbeddings                 bool
	Position                                               position.Kind
	RotaryBase, Epsilon, Dropout                           float64
	Seed                                                   int64
}
type Transformer struct {
	o                      TransformerOptions
	params                 *parameter.Store
	blocks                 [][2]int
	normStart, outputStart int
	layout                 []parameter.Info
	closed                 bool
}

func (o TransformerOptions) block() transformer.Options {
	return transformer.Options{Tokens: o.MaxTokens, Features: o.Features, Heads: o.Heads, Hidden: o.Hidden, Causal: o.Causal, Rotary: o.Position == position.Rotary, RMSNorm: o.RMSNorm, NoBias: o.NoBias, RotaryBase: o.RotaryBase, Epsilon: o.Epsilon, Dropout: o.Dropout}
}
func NewEncoder(ctx context.Context, e *compute.Execution, o TransformerOptions) (*Transformer, error) {
	o.Causal = false
	return NewTransformer(ctx, e, o)
}
func NewDecoder(ctx context.Context, e *compute.Execution, o TransformerOptions) (*Transformer, error) {
	o.Causal = true
	return NewTransformer(ctx, e, o)
}
func NewTransformer(ctx context.Context, e *compute.Execution, o TransformerOptions) (*Transformer, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	b, err := transformer.Canonical(o.block())
	if err != nil {
		return nil, err
	}
	if o.Layers < 1 || o.Vocabulary < 2 || o.Position > position.None || o.Vocabulary > math.MaxInt32/o.Features || o.MaxTokens > math.MaxInt32/o.Vocabulary {
		return nil, learning.ErrDimension
	}
	o.Hidden, o.Epsilon, o.RotaryBase = b.Hidden, b.Epsilon, b.RotaryBase
	m := &Transformer{o: o}
	p := []parameter.Spec{{Name: "embedding.token", Rows: o.Vocabulary, Cols: o.Features, Init: initialization.Normal(0, .02)}}
	if o.Position == position.Learned {
		p = append(p, parameter.Spec{Name: "embedding.position", Rows: o.MaxTokens, Cols: o.Features, Init: initialization.Normal(0, .02)})
	}
	_, spec, err := transformer.New(b).Plan(o.MaxTokens * o.Features)
	if err != nil {
		return nil, err
	}
	for i := 0; i < o.Layers; i++ {
		start := len(p)
		for _, s := range spec {
			s.Name = fmt.Sprintf("block.%d.%s", i, s.Name)
			p = append(p, s)
		}
		m.blocks = append(m.blocks, [2]int{start, len(p)})
	}
	m.normStart = len(p)
	p = append(p, transformer.NormSpecs("norm", o.Features, o.RMSNorm)...)
	m.outputStart = len(p)
	if !o.TieEmbeddings {
		p = append(p, parameter.Spec{Name: "output.weight", Rows: o.Features, Cols: o.Vocabulary})
	}
	if !o.NoBias {
		p = append(p, parameter.Spec{Name: "output.bias", Rows: 1, Cols: o.Vocabulary, Init: initialization.Zeros})
	}
	m.params, err = parameter.New(ctx, e, p, o.Seed)
	if err != nil {
		return nil, err
	}
	m.layout = m.params.Layout()
	return m, nil
}
func (m *Transformer) Options() TransformerOptions { return m.o }
func (m *Transformer) Execution() *compute.Execution {
	if m == nil || m.closed {
		return nil
	}
	return m.params.Execution()
}
func (m *Transformer) Parameters() *parameter.Store {
	if m == nil || m.closed {
		return nil
	}
	return m.params
}
func (m *Transformer) Close() error {
	if m == nil {
		return nil
	}
	m.closed = true
	return m.params.Close()
}
func (m *Transformer) validate(ids []int, batch, tokens, offset int) error {
	if m == nil || m.closed || m.Execution() == nil {
		return compute.ErrClosed
	}
	if batch < 1 || tokens < 1 || offset < 0 || offset > m.o.MaxTokens || tokens > m.o.MaxTokens-offset || batch > math.MaxInt32/tokens || len(ids) != batch*tokens || len(ids) > math.MaxInt32/m.o.Vocabulary || len(ids) > math.MaxInt32/m.o.Features {
		return learning.ErrDimension
	}
	for _, id := range ids {
		if id < 0 || id >= m.o.Vocabulary {
			return learning.ErrDimension
		}
	}
	return nil
}

// ValidateTokens checks IDs and dimensions without executing tensor operations.
func (m *Transformer) ValidateTokens(ids []int, batch, tokens int) error {
	return m.validate(ids, batch, tokens, 0)
}

func (m *Transformer) Forward(ctx context.Context, t *ad.Tape, ids []int, batch, tokens int, training bool) (Pass, error) {
	return m.forward64(ctx, t, ids, batch, tokens, training, false)
}

// ForwardFeatures returns final normalized hidden token representations.
func (m *Transformer) ForwardFeatures(ctx context.Context, t *ad.Tape, ids []int, batch, tokens int, training bool) (Pass, error) {
	return m.forward64(ctx, t, ids, batch, tokens, training, true)
}
func (m *Transformer) forward64(ctx context.Context, t *ad.Tape, ids []int, batch, tokens int, training, features bool) (Pass, error) {
	if err := m.validate(ids, batch, tokens, 0); err != nil {
		return Pass{}, err
	}
	flat, err := m.params.Flat()
	if err != nil {
		return Pass{}, err
	}
	result, _, _, err := forwardTokens(ctx, m, t, flat, ids, batch, tokens, training, features, 0, nil, nil)
	return result, err
}

// ForwardFloat32 borrows a resident FP32 mirror of the parameter layout.
func (m *Transformer) ForwardFloat32(ctx context.Context, t *ad.Tape32, flat view.Vector[float32], ids []int, batch, tokens int, training bool) (Pass, error) {
	if err := m.validate(ids, batch, tokens, 0); err != nil {
		return Pass{}, err
	}
	result, _, _, err := forwardTokens(ctx, m, t, flat, ids, batch, tokens, training, false, 0, nil, nil)
	return result, err
}
func forwardTokens[T ad.Real](ctx context.Context, m *Transformer, t *ad.TapeOf[T], flat view.Vector[T], ids []int, batch, tokens int, training, features bool, offset int, pastKeys, pastValues []ad.Tensor) (pass Pass, keys, values []ad.Tensor, err error) {
	if err = m.validate(ids, batch, tokens, offset); err != nil {
		return
	}
	if err = check.Context(ctx); err != nil {
		return
	}
	if t.Execution() == nil {
		return Pass{}, nil, nil, compute.ErrInvalidExecution
	}
	if t.Execution().Device() != m.Execution().Device() {
		return Pass{}, nil, nil, view.ErrDeviceMismatch
	}
	if flat.Len() != m.params.Len() {
		err = learning.ErrDimension
		return
	}
	o := m.o
	f := o.Features
	p := make([]ad.Tensor, len(m.layout))
	for i, s := range m.layout {
		v, e := flat.Slice(s.Offset, s.Offset+s.Len())
		if e != nil {
			return Pass{}, nil, nil, e
		}
		p[i], e = t.Borrow(ctx, s.Rows, s.Cols, v, training)
		if e != nil {
			return Pass{}, nil, nil, e
		}
	}
	for b := 0; b < batch; b++ {
		indices := make([]int32, tokens*f)
		for j, id := range ids[b*tokens : (b+1)*tokens] {
			for k := 0; k < f; k++ {
				indices[j*f+k] = int32(id*f + k)
			}
		}
		x, e := t.Remap(ctx, p[0], tokens, f, indices)
		if e != nil {
			return Pass{}, nil, nil, e
		}
		switch o.Position {
		case position.Sinusoidal:
			pos, e := position.Encoding(ctx, t, tokens, f, offset)
			if e != nil {
				return Pass{}, nil, nil, e
			}
			x, e = t.Add(ctx, x, pos)
			if e != nil {
				return Pass{}, nil, nil, e
			}
		case position.Learned:
			pos, e := t.SliceFlat(ctx, p[1], offset*f, tokens, f)
			if e != nil {
				return Pass{}, nil, nil, e
			}
			x, e = t.Add(ctx, x, pos)
			if e != nil {
				return Pass{}, nil, nil, e
			}
		}
		for i, s := range m.blocks {
			var pk, pv *ad.Tensor
			if len(pastKeys) > 0 {
				pk, pv = &pastKeys[i], &pastValues[i]
			}
			var k, v ad.Tensor
			x, k, v, e = transformer.Rows(ctx, t, x, p[s[0]:s[1]], o.block(), training, offset, pk, pv)
			if e != nil {
				return Pass{}, nil, nil, e
			}
			if batch == 1 {
				keys = append(keys, k)
				values = append(values, v)
			}
		}
		x, e = transformer.Normalize(ctx, t, x, p[m.normStart:m.outputStart], o.Epsilon, o.RMSNorm)
		if e != nil {
			return Pass{}, nil, nil, e
		}
		if !features {
			var w ad.Tensor
			i := m.outputStart
			if o.TieEmbeddings {
				w, e = t.Transpose(ctx, p[0])
				if e != nil {
					return Pass{}, nil, nil, e
				}
			} else {
				w = p[i]
				i++
			}
			x, e = t.MatMul(ctx, x, w)
			if e != nil {
				return Pass{}, nil, nil, e
			}
			if !o.NoBias {
				x, e = t.AddBias(ctx, x, p[i])
				if e != nil {
					return Pass{}, nil, nil, e
				}
			}
		}
		if b == 0 {
			pass.Output = x
		} else {
			pass.Output, e = attention.ConcatRows(ctx, t, pass.Output, x)
			if e != nil {
				return Pass{}, nil, nil, e
			}
		}
	}
	pass.Parameters = p
	return
}

// Predict returns detached row-major logits. Encode returns hidden features.
func (m *Transformer) Predict(ctx context.Context, ids []int, batch, tokens int) ([]float64, error) {
	return m.predict(ctx, ids, batch, tokens, false)
}
func (m *Transformer) Encode(ctx context.Context, ids []int, batch, tokens int) ([]float64, error) {
	return m.predict(ctx, ids, batch, tokens, true)
}
func (m *Transformer) predict(ctx context.Context, ids []int, batch, tokens int, features bool) (result []float64, err error) {
	if err = m.validate(ids, batch, tokens, 0); err != nil {
		return nil, err
	}
	t, err := ad.New(ctx, m.Execution())
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, t.Close()) }()
	p, err := m.forward64(ctx, t, ids, batch, tokens, false, features)
	if err != nil {
		return nil, err
	}
	return t.Values(ctx, p.Output)
}

type TransformerSnapshot struct {
	Options TransformerOptions
	Values  []float64
}

func (m *Transformer) Snapshot(ctx context.Context) (TransformerSnapshot, error) {
	if m.Execution() == nil {
		return TransformerSnapshot{}, compute.ErrClosed
	}
	v, e := m.params.Values(ctx)
	return TransformerSnapshot{m.o, v}, e
}
func (m *Transformer) ValidateSnapshot(s TransformerSnapshot) error {
	if m.Execution() == nil {
		return compute.ErrClosed
	}
	if s.Options != m.o {
		return learning.ErrInvalidOption
	}
	if len(s.Values) != m.params.Len() {
		return learning.ErrDimension
	}
	return check.Values(s.Values)
}
func (m *Transformer) Restore(ctx context.Context, s TransformerSnapshot) error {
	if err := m.ValidateSnapshot(s); err != nil {
		return err
	}
	return m.params.Load(ctx, s.Values)
}
