package training

import (
	"context"
	"errors"
	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/model"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/convert"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

type Precision uint8

const (
	Float64 Precision = iota
	// MixedFloat32 uses FP32 forward/backward, FP64 master weights, gradients
	// accumulator and optimizer moments. No FP16/BF16 kernels are required.
	MixedFloat32
)

type TokenTrainerOptions struct {
	Optimizer stochastic.Config
	Schedule  Schedule
	Precision Precision
	// Static loss scale; defaults to 1. Nonfinite updates are rejected.
	LossScale float64
}

// TokenBatch holds equal-length sequences in batch-major order. Targets -1
// are ignored by the loss, not by self-attention; shift targets for language
// modeling before passing a batch to the trainer.
type TokenBatch struct {
	IDs, Targets  []int
	Batch, Tokens int
}
type TokenTrainer struct {
	m           *model.Transformer
	o           TokenTrainerOptions
	w           *resident.Workspace
	opt         *stochastic.Resident
	t64         *ad.Tape
	t32         *ad.Tape32
	acc, grad   view.Vector[float64]
	mirror, g32 view.Vector[float32]
	closed      bool
}

func NewTokenTrainer(ctx context.Context, m *model.Transformer, o TokenTrainerOptions) (result *TokenTrainer, err error) {
	if m.Execution() == nil {
		return nil, compute.ErrInvalidExecution
	}
	if o.Precision > MixedFloat32 {
		return nil, learning.ErrInvalidOption
	}
	if o.LossScale == 0 {
		o.LossScale = 1
	}
	if !(o.LossScale > 0) || math.IsInf(o.LossScale, 0) || o.Precision == MixedFloat32 && (float32(o.LossScale) == 0 || math.IsInf(float64(float32(o.LossScale)), 0)) {
		return nil, learning.ErrInvalidOption
	}
	o.Schedule, err = o.Schedule.canonical()
	if err != nil {
		return nil, err
	}
	e := m.Execution()
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	t := &TokenTrainer{m: m, o: o, w: w}
	defer func() {
		if err != nil {
			err = errors.Join(err, t.Close())
		}
	}()
	n := m.Parameters().Len()
	t.opt, err = stochastic.NewResident(ctx, e, n, o.Optimizer)
	if err != nil {
		return nil, err
	}
	t.o.Optimizer = t.opt.Config()
	t.acc, err = resident.Alloc[float64](ctx, w, n)
	if err != nil {
		return nil, err
	}
	t.grad, err = resident.Alloc[float64](ctx, w, n)
	if err != nil {
		return nil, err
	}
	if o.Precision == MixedFloat32 {
		t.t32, err = ad.NewFloat32(ctx, e)
		if err != nil {
			return nil, err
		}
		t.mirror, err = resident.Alloc[float32](ctx, w, n)
		if err != nil {
			return nil, err
		}
		t.g32, err = resident.Alloc[float32](ctx, w, n)
		if err != nil {
			return nil, err
		}
	} else {
		t.t64, err = ad.New(ctx, e)
		if err != nil {
			return nil, err
		}
	}
	return t, nil
}
func (t *TokenTrainer) Steps() uint64 {
	if t == nil || t.opt == nil {
		return 0
	}
	return t.opt.Steps()
}
func (t *TokenTrainer) Options() TokenTrainerOptions { return t.o }

func (t *TokenTrainer) Model() *model.Transformer {
	if t == nil || t.closed {
		return nil
	}
	return t.m
}
func (t *TokenTrainer) Close() error {
	if t == nil || t.closed {
		return nil
	}
	t.closed = true
	var e error
	if t.t64 != nil {
		e = errors.Join(e, t.t64.Close())
	}
	if t.t32 != nil {
		e = errors.Join(e, t.t32.Close())
	}
	if t.opt != nil {
		e = errors.Join(e, t.opt.Close())
	}
	return errors.Join(e, t.w.Close())
}

// TokenCrossEntropy computes mean sparse categorical cross-entropy over valid
// targets without materializing dense one-hot labels.
func TokenCrossEntropy[T ad.Real](ctx context.Context, t *ad.TapeOf[T], logits ad.Tensor, targets []int) (ad.Tensor, error) {
	if e := t.Validate(ctx, logits); e != nil {
		return ad.Tensor{}, e
	}
	if len(targets) != logits.Rows() || logits.Rows() > math.MaxInt32/logits.Cols() {
		return ad.Tensor{}, learning.ErrDimension
	}
	idx := make([]int32, 0, len(targets))
	for i, y := range targets {
		if y == -1 {
			continue
		}
		if y < 0 || y >= logits.Cols() {
			return ad.Tensor{}, learning.ErrDimension
		}
		idx = append(idx, int32(i*logits.Cols()+y))
	}
	if len(idx) == 0 {
		return ad.Tensor{}, learning.ErrDimension
	}
	x, e := t.LogSoftmaxRows(ctx, logits)
	if e != nil {
		return x, e
	}
	x, e = t.Remap(ctx, x, len(idx), 1, idx)
	if e != nil {
		return x, e
	}
	x, e = t.Mean(ctx, x)
	if e != nil {
		return x, e
	}
	return t.Scale(ctx, x, -1)
}
func lossBackward[T ad.Real](ctx context.Context, t *ad.TapeOf[T], pass model.Pass, targets []int, scale float64, g view.Vector[T]) (float64, error) {
	l, e := TokenCrossEntropy(ctx, t, pass.Output, targets)
	if e != nil {
		return 0, e
	}
	vals, e := t.Values(ctx, l)
	if e != nil {
		return 0, e
	}
	value := float64(vals[0])
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return 0, learning.ErrNonFinite
	}
	if scale != 1 {
		l, e = t.Scale(ctx, l, scale)
		if e != nil {
			return 0, e
		}
	}
	if e = t.Backward(ctx, l); e != nil {
		return 0, e
	}
	if e = t.CopyGradients(ctx, g, pass.Parameters); e != nil {
		return 0, e
	}
	return value, nil
}
func (t *TokenTrainer) Step(ctx context.Context, b TokenBatch) (float64, error) {
	return t.StepAccumulated(ctx, b)
}

// StepAccumulated performs one optimizer step for multiple microbatches.
// Gradients are weighted by nonignored target counts, not microbatch size.
func (t *TokenTrainer) StepAccumulated(ctx context.Context, batches ...TokenBatch) (float64, error) {
	if t == nil || t.closed || t.m.Execution() == nil {
		return 0, compute.ErrClosed
	}
	if ctx == nil {
		return 0, learning.ErrInvalidOption
	}
	if e := ctx.Err(); e != nil {
		return 0, e
	}
	counts := make([]int, len(batches))
	total := 0
	vocab := t.m.Options().Vocabulary
	for i, b := range batches {
		if e := t.m.ValidateTokens(b.IDs, b.Batch, b.Tokens); e != nil {
			return 0, e
		}
		if len(b.Targets) != len(b.IDs) {
			return 0, learning.ErrDimension
		}
		for _, id := range b.Targets {
			if id == -1 {
				continue
			}
			if id < 0 || id >= vocab {
				return 0, learning.ErrDimension
			}
			counts[i]++
		}
		if counts[i] > math.MaxInt-total {
			return 0, learning.ErrDimension
		}
		total += counts[i]
	}
	if total == 0 {
		return 0, learning.ErrDimension
	}
	rate, e := t.o.Schedule.Rate(t.o.Optimizer.LearningRate, t.Steps())
	if e != nil {
		return 0, e
	}
	exec := t.m.Execution()
	flat, e := t.m.Parameters().Flat()
	if e != nil {
		return 0, e
	}
	if e = vector.Float64().Fill(ctx, exec, t.acc, 0); e != nil {
		return 0, e
	}
	if t.o.Precision == MixedFloat32 {
		if e = convert.Float64ToFloat32().Convert(ctx, exec, t.mirror, flat); e != nil {
			return 0, e
		}
	}
	mean := 0.
	for i, b := range batches {
		if counts[i] == 0 {
			continue
		}
		seed := uint64(t.m.Options().Seed) + 0x9e3779b97f4a7c15*(t.Steps()+1) + 0xbf58476d1ce4e5b9*uint64(i)
		var value float64
		if t.o.Precision == MixedFloat32 {
			a := t.t32
			if e = a.Reset(ctx); e != nil {
				return 0, e
			}
			if e = a.SetSeed(ctx, seed); e != nil {
				return 0, e
			}
			pass, e := t.m.ForwardFloat32(ctx, a, t.mirror, b.IDs, b.Batch, b.Tokens, true)
			if e != nil {
				return 0, e
			}
			value, e = lossBackward(ctx, a, pass, b.Targets, t.o.LossScale, t.g32)
			if e != nil {
				return 0, e
			}
			if e = convert.Float32ToFloat64().Convert(ctx, exec, t.grad, t.g32); e != nil {
				return 0, e
			}
		} else {
			a := t.t64
			if e = a.Reset(ctx); e != nil {
				return 0, e
			}
			if e = a.SetSeed(ctx, seed); e != nil {
				return 0, e
			}
			pass, e := t.m.Forward(ctx, a, b.IDs, b.Batch, b.Tokens, true)
			if e != nil {
				return 0, e
			}
			value, e = lossBackward(ctx, a, pass, b.Targets, t.o.LossScale, t.grad)
			if e != nil {
				return 0, e
			}
		}
		weight := float64(counts[i]) / float64(total)
		mean += value * weight
		if e = vector.Float64().AXPBY(ctx, exec, t.acc, t.grad, weight/t.o.LossScale, 1); e != nil {
			return 0, e
		}
	}
	if math.IsInf(mean, 0) || math.IsNaN(mean) {
		return 0, learning.ErrNonFinite
	}
	t.m.Parameters().MarkUpdated()
	if e = t.opt.StepWithLearningRate(ctx, flat, t.acc, rate); e != nil {
		return 0, e
	}
	return mean, nil
}

type TokenTrainerSnapshot struct {
	Options TokenTrainerOptions
	State   stochastic.State
}

func (t *TokenTrainer) Snapshot(ctx context.Context) (TokenTrainerSnapshot, error) {
	if t == nil || t.closed {
		return TokenTrainerSnapshot{}, compute.ErrClosed
	}
	s, e := t.opt.State(ctx)
	return TokenTrainerSnapshot{t.o, s}, e
}
func (t *TokenTrainer) ValidateSnapshot(s TokenTrainerSnapshot) error {
	if t == nil || t.closed {
		return compute.ErrClosed
	}
	if s.Options != t.o {
		return learning.ErrInvalidOption
	}
	return t.opt.ValidateState(s.State)
}
func (t *TokenTrainer) Restore(ctx context.Context, s TokenTrainerSnapshot) error {
	if err := t.ValidateSnapshot(s); err != nil {
		return err
	}
	return t.opt.Restore(ctx, s.State)
}
