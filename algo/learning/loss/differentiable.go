package loss

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/numeric/differentiation/autodiff/rule"
	"go-toolkit/ds/matrix/dense"
	"math"
)

// Kind selects a differentiable mean objective. BinaryLogits requires exact
// binary targets and raw logits; CategoricalLogits accepts normalized
// nonnegative class distributions per row, including one-hot targets.
type Kind uint8

const (
	SquaredError Kind = iota
	AbsoluteError
	BinaryLogits
	CategoricalLogits
)

func (k Kind) ValidateTargets(y dense.Matrix[float64]) error {
	if err := check.Matrix(y); err != nil {
		return err
	}
	if k > CategoricalLogits {
		return learning.ErrInvalidOption
	}
	if k == BinaryLogits {
		for _, v := range y.Data() {
			if v != 0 && v != 1 {
				return learning.ErrInvalidLabel
			}
		}
	}
	if k == CategoricalLogits {
		if y.Cols() < 2 {
			return learning.ErrDimension
		}
		for i := 0; i < y.Rows(); i++ {
			var sum float64
			for _, v := range y.Row(i) {
				if v < 0 || v > 1 {
					return learning.ErrInvalidLabel
				}
				sum += v
			}
			if math.Abs(sum-1) > 1e-12 {
				return learning.ErrInvalidLabel
			}
		}
	}
	return nil
}

// Tensor builds a scalar loss on an existing tape. Targets must have
// been validated using ValidateTargets before upload. Shapes must match.
func (k Kind) Tensor(ctx context.Context, t *ad.Tape, y, p ad.Tensor) (ad.Tensor, error) {
	if y.Rows() != p.Rows() || y.Cols() != p.Cols() || y.Rows() < 1 || y.Cols() < 1 {
		return ad.Tensor{}, learning.ErrDimension
	}
	switch k {
	case SquaredError, AbsoluteError:
		d, err := t.Sub(ctx, p, y)
		if err != nil {
			return ad.Tensor{}, err
		}
		op := rule.Square
		if k == AbsoluteError {
			op = rule.Abs
		}
		v, err := t.Unary(ctx, op, d, 0)
		if err != nil {
			return ad.Tensor{}, err
		}
		return t.Mean(ctx, v)
	case BinaryLogits:
		// softplus(-z)*y + softplus(z)*(1-y) avoids both log(0) and
		// cancellation of softplus(z)-z for a large positive correct logit.
		neg, err := t.Scale(ctx, p, -1)
		if err != nil {
			return ad.Tensor{}, err
		}
		posLoss, err := t.Unary(ctx, rule.Softplus, neg, 0)
		if err != nil {
			return ad.Tensor{}, err
		}
		negLoss, err := t.Unary(ctx, rule.Softplus, p, 0)
		if err != nil {
			return ad.Tensor{}, err
		}
		complement, err := t.Scale(ctx, y, -1)
		if err != nil {
			return ad.Tensor{}, err
		}
		complement, err = t.AddScalar(ctx, complement, 1)
		if err != nil {
			return ad.Tensor{}, err
		}
		a, err := t.Mul(ctx, y, posLoss)
		if err != nil {
			return ad.Tensor{}, err
		}
		b, err := t.Mul(ctx, complement, negLoss)
		if err != nil {
			return ad.Tensor{}, err
		}
		v, err := t.Add(ctx, a, b)
		if err != nil {
			return ad.Tensor{}, err
		}
		return t.Mean(ctx, v)
	case CategoricalLogits:
		if y.Cols() < 2 {
			return ad.Tensor{}, learning.ErrDimension
		}
		lp, err := t.LogSoftmaxRows(ctx, p)
		if err != nil {
			return ad.Tensor{}, err
		}
		v, err := t.Mul(ctx, y, lp)
		if err != nil {
			return ad.Tensor{}, err
		}
		s, err := t.Sum(ctx, v)
		if err != nil {
			return ad.Tensor{}, err
		}
		return t.Scale(ctx, s, -1/float64(y.Rows()))
	default:
		return ad.Tensor{}, learning.ErrInvalidOption
	}
}

// Evaluate computes the host reference objective with identical reductions.
func (k Kind) Evaluate(y, p dense.Matrix[float64]) (float64, error) {
	if err := k.ValidateTargets(y); err != nil {
		return 0, err
	}
	if !p.Valid() || p.Rows() != y.Rows() || p.Cols() != y.Cols() {
		return 0, learning.ErrDimension
	}
	switch k {
	case SquaredError:
		return MSE(y.Data(), p.Data())
	case AbsoluteError:
		return MAE(y.Data(), p.Data())
	case BinaryLogits:
		return BinaryCrossEntropyLogits(y.Data(), p.Data())
	case CategoricalLogits:
		if err := check.Matrix(p); err != nil {
			return 0, err
		}
		var loss float64
		for i := 0; i < y.Rows(); i++ {
			row := p.Row(i)
			maximum := row[0]
			for _, v := range row[1:] {
				maximum = max(maximum, v)
			}
			var sum float64
			for _, v := range row {
				sum += math.Exp(v - maximum)
			}
			logSum := math.Log(sum)
			for j, v := range row {
				if y.At(i, j) != 0 {
					loss += y.At(i, j) * (logSum - (v - maximum)) / float64(y.Rows())
				}
			}
		}
		return finiteResult(loss)
	}
	return 0, learning.ErrInvalidOption
}
