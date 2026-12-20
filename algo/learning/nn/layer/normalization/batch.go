package normalization

import (
	"context"
	"errors"
	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/nn/layer"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/numeric/differentiation/autodiff/rule"
	"go-toolkit/compute"
	"go-toolkit/compute/view"
	"math"
)

// BatchOptions uses momentum as the weight of the latest minibatch (default .1).
// The running variance tracks population variance, not its unbiased estimate.
type BatchOptions struct {
	Options
	Momentum float64
}

// Batch is an immutable specification. A model binds its own running state.
type Batch struct{ o BatchOptions }

func BatchNorm(o BatchOptions) Batch { return Batch{o} }
func (b Batch) momentum() float64 {
	if b.o.Momentum == 0 {
		return .1
	}
	return b.o.Momentum
}
func (b Batch) Plan(in int) (int, []parameter.Spec, error) {
	if in < 1 || in > math.MaxInt/16 {
		return 0, nil, learning.ErrDimension
	}
	if !validEpsilon(epsilon(b.o.Epsilon)) || !(b.momentum() > 0 && b.momentum() <= 1) {
		return 0, nil, learning.ErrInvalidOption
	}
	size, err := b.o.width(in)
	if err != nil {
		return 0, nil, err
	}
	return in, affine(size, b.o.NoAffine, false), nil
}

// Forward is only valid on the model-bound layer returned by Bind.
func (b Batch) Forward(context.Context, *ad.Tape, ad.Tensor, []ad.Tensor, bool) (ad.Tensor, error) {
	return ad.Tensor{}, learning.ErrInvalidOption
}

type batchBound struct {
	Batch
	w              *resident.Workspace
	size, input    int
	mean, variance view.Vector[float64]
}

func (b Batch) Bind(ctx context.Context, e *compute.Execution, in int) (layer.Stateful, error) {
	if _, _, err := b.Plan(in); err != nil {
		return nil, err
	}
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	size, _ := b.o.width(in)
	r := &batchBound{Batch: b, w: w, size: size, input: in}
	r.mean, err = resident.Upload(ctx, w, make([]float64, size))
	if err != nil {
		return nil, errors.Join(err, r.Close())
	}
	v := make([]float64, size)
	for i := range v {
		v[i] = 1
	}
	r.variance, err = resident.Upload(ctx, w, v)
	if err != nil {
		return nil, errors.Join(err, r.Close())
	}
	return r, nil
}
func (b *batchBound) Close() error {
	if b.w == nil {
		return nil
	}
	err := b.w.Close()
	b.w = nil
	return err
}
func (b *batchBound) State(ctx context.Context) ([]float64, error) {
	if b.w == nil {
		return nil, compute.ErrClosed
	}
	m, err := resident.Download(ctx, b.w, b.mean)
	if err != nil {
		return nil, err
	}
	v, err := resident.Download(ctx, b.w, b.variance)
	if err != nil {
		return nil, err
	}
	return append(m, v...), nil
}
func (b *batchBound) ValidateState(s []float64) error {
	if b.w == nil {
		return compute.ErrClosed
	}
	if len(s) != 2*b.size {
		return learning.ErrDimension
	}
	if err := check.Values(s); err != nil {
		return err
	}
	for _, v := range s[b.size:] {
		if v < 0 {
			return learning.ErrInvalidOption
		}
	}
	return nil
}
func (b *batchBound) RestoreState(ctx context.Context, s []float64) error {
	if err := b.ValidateState(s); err != nil {
		return err
	}
	if err := resident.Write(ctx, b.w, b.mean, s[:b.size]); err != nil {
		return err
	}
	return resident.Write(ctx, b.w, b.variance, s[b.size:])
}
func (b *batchBound) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, p []ad.Tensor, training bool) (ad.Tensor, error) {
	if b.w == nil {
		return ad.Tensor{}, compute.ErrClosed
	}
	if err := t.Validate(ctx, x); err != nil {
		return ad.Tensor{}, err
	}
	if x.Cols() != b.input {
		return ad.Tensor{}, learning.ErrDimension
	}
	_, spec, err := b.Plan(x.Cols())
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
	orig := x
	x, err = t.Reshape(ctx, x, x.Rows()*(x.Cols()/b.size), b.size)
	if err != nil {
		return ad.Tensor{}, err
	}
	var mean, variance, center ad.Tensor
	if training {
		mean, err = t.SumRows(ctx, x)
		if err == nil {
			mean, err = t.Scale(ctx, mean, 1/float64(x.Rows()))
		}
	} else {
		mean, err = t.Borrow(ctx, 1, b.size, b.mean, false)
		if err == nil {
			mean, err = t.Copy(ctx, mean)
		}
	}
	if err != nil {
		return ad.Tensor{}, err
	}
	neg, err := t.Scale(ctx, mean, -1)
	if err != nil {
		return ad.Tensor{}, err
	}
	center, err = t.AddBias(ctx, x, neg)
	if err != nil {
		return ad.Tensor{}, err
	}
	if training {
		sq, e := t.Square(ctx, center)
		if e != nil {
			return ad.Tensor{}, e
		}
		variance, err = t.SumRows(ctx, sq)
		if err == nil {
			variance, err = t.Scale(ctx, variance, 1/float64(x.Rows()))
		}
	} else {
		variance, err = t.Borrow(ctx, 1, b.size, b.variance, false)
		if err == nil {
			variance, err = t.Copy(ctx, variance)
		}
	}
	if err != nil {
		return ad.Tensor{}, err
	}
	den, err := t.AddScalar(ctx, variance, epsilon(b.o.Epsilon))
	if err != nil {
		return ad.Tensor{}, err
	}
	inv, err := t.Unary(ctx, rule.Pow, den, -.5)
	if err != nil {
		return ad.Tensor{}, err
	}
	z, err := t.MulRow(ctx, center, inv)
	if err != nil {
		return ad.Tensor{}, err
	}
	z, err = applyAffine(ctx, t, z, p, spec)
	if err != nil {
		return ad.Tensor{}, err
	}
	if training {
		decay := 1 - b.momentum()
		if err = t.StageBlendInto(ctx, b.mean, mean, decay); err != nil {
			return ad.Tensor{}, err
		}
		if err = t.StageBlendInto(ctx, b.variance, variance, decay); err != nil {
			return ad.Tensor{}, err
		}
	}
	return t.Reshape(ctx, z, orig.Rows(), orig.Cols())
}
