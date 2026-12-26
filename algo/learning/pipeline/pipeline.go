// Package pipeline composes fitted transformations and concrete predictors.
// Each Fit creates fresh stages using training rows only.
package pipeline

import (
	"context"
	"fmt"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
)

type Transformer interface {
	Transform(dense.Matrix[float64]) (dense.Matrix[float64], error)
}
type Stage func(dense.Matrix[float64]) (Transformer, error)
type Predictor[Y any] interface {
	Predict(dense.Matrix[float64]) ([]Y, error)
}

// Adapt converts a concrete transform fit function into a pipeline stage.
func Adapt[T Transformer](fit func(dense.Matrix[float64]) (T, error)) Stage {
	if fit == nil {
		return nil
	}
	return func(x dense.Matrix[float64]) (Transformer, error) { return fit(x) }
}

// Transform adapts a stateless transform to a stage.
func Transform(fn func(dense.Matrix[float64]) (dense.Matrix[float64], error)) Stage {
	if fn == nil {
		return nil
	}
	return func(dense.Matrix[float64]) (Transformer, error) { return transformFunc(fn), nil }
}

type transformFunc func(dense.Matrix[float64]) (dense.Matrix[float64], error)

func (f transformFunc) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) { return f(x) }

// Chain owns fitted transformations; transforming never fits new state.
type Chain struct {
	stages   []Transformer
	features int
}

func FitChain(x dense.Matrix[float64], stages ...Stage) (*Chain, dense.Matrix[float64], error) {
	if !x.Valid() {
		return nil, dense.Matrix[float64]{}, learning.ErrDimension
	}
	m := &Chain{features: x.Cols()}
	v := x.Clone()
	for i, fit := range stages {
		if fit == nil {
			return nil, dense.Matrix[float64]{}, learning.ErrInvalidOption
		}
		t, err := fit(v)
		if err != nil {
			return nil, dense.Matrix[float64]{}, fmt.Errorf("stage %d fit: %w", i, err)
		}
		if t == nil {
			return nil, dense.Matrix[float64]{}, learning.ErrNotFitted
		}
		v, err = t.Transform(v)
		if err != nil {
			return nil, dense.Matrix[float64]{}, fmt.Errorf("stage %d transform: %w", i, err)
		}
		if !v.Valid() || v.Rows() != x.Rows() {
			return nil, dense.Matrix[float64]{}, learning.ErrDimension
		}
		m.stages = append(m.stages, t)
	}
	return m, v, nil
}
func (m *Chain) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || m.features == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if !x.Valid() || x.Cols() != m.features {
		return dense.Matrix[float64]{}, learning.ErrDimension
	}
	v := x.Clone()
	for i, t := range m.stages {
		var err error
		v, err = t.Transform(v)
		if err != nil {
			return dense.Matrix[float64]{}, fmt.Errorf("stage %d transform: %w", i, err)
		}
		if !v.Valid() || v.Rows() != x.Rows() {
			return dense.Matrix[float64]{}, learning.ErrDimension
		}
	}
	return v, nil
}

type Model[Y any, M Predictor[Y]] struct {
	chain     *Chain
	estimator M
}

func Fit[Y any, M Predictor[Y]](ctx context.Context, x dense.Matrix[float64], y []Y, fit func(context.Context, dense.Matrix[float64], []Y) (M, error), stages ...Stage) (*Model[Y, M], error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if len(y) != x.Rows() {
		return nil, learning.ErrDimension
	}
	if fit == nil {
		return nil, learning.ErrInvalidOption
	}
	chain, v, err := FitChain(x, stages...)
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	m, err := fit(ctx, v, y)
	if err != nil {
		return nil, err
	}
	return &Model[Y, M]{chain, m}, nil
}
func (m *Model[Y, M]) Predict(x dense.Matrix[float64]) ([]Y, error) {
	if m == nil || m.chain == nil {
		return nil, learning.ErrNotFitted
	}
	v, err := m.chain.Transform(x)
	if err != nil {
		return nil, err
	}
	out, err := m.estimator.Predict(v)
	if err != nil {
		return nil, err
	}
	if len(out) != x.Rows() {
		return nil, learning.ErrDimension
	}
	return out, nil
}
