package pipeline

import (
	"encoding"
	"fmt"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/modelio"
)

type chainState struct {
	Features int
	Stages   [][]byte
}
type modelState struct{ Chain, Estimator []byte }

// RestoreStage loads a fresh fitted transformer. Callers explicitly specify
// stage types and order; arbitrary code and function closures are not stored.
type RestoreStage func([]byte) (Transformer, error)

// AdaptRestore wraps a constructor of a binary-decodable transformer.
func AdaptRestore[T interface {
	Transformer
	encoding.BinaryUnmarshaler
}](create func() T) RestoreStage {
	if create == nil {
		return nil
	}
	return func(b []byte) (Transformer, error) {
		t := create()
		if err := t.UnmarshalBinary(b); err != nil {
			return nil, err
		}
		return t, nil
	}
}

// MarshalBinary requires all fitted stages to implement BinaryMarshaler.
func (m *Chain) MarshalBinary() ([]byte, error) {
	if m == nil || m.features == 0 {
		return nil, learning.ErrNotFitted
	}
	s := chainState{Features: m.features, Stages: make([][]byte, len(m.stages))}
	for i, t := range m.stages {
		codec, ok := t.(encoding.BinaryMarshaler)
		if !ok {
			return nil, fmt.Errorf("stage %d: %w: not serializable", i, learning.ErrInvalidOption)
		}
		b, err := codec.MarshalBinary()
		if err != nil {
			return nil, err
		}
		s.Stages[i] = b
	}
	return modelio.Encode("pipeline.chain", s)
}

// RestoreChain restores fitted stages in explicit caller-supplied order.
func RestoreChain(b []byte, stages ...RestoreStage) (*Chain, error) {
	var s chainState
	if err := modelio.Decode(b, "pipeline.chain", &s); err != nil {
		return nil, err
	}
	if s.Features < 1 || len(stages) != len(s.Stages) {
		return nil, learning.ErrDimension
	}
	m := &Chain{features: s.Features}
	for i, restore := range stages {
		if restore == nil {
			return nil, learning.ErrInvalidOption
		}
		t, err := restore(s.Stages[i])
		if err != nil {
			return nil, fmt.Errorf("stage %d: %w", i, err)
		}
		if t == nil {
			return nil, learning.ErrNotFitted
		}
		m.stages = append(m.stages, t)
	}
	return m, nil
}

// MarshalBinary serializes the fitted preprocessing and estimator together,
// provided all components support BinaryMarshaler.
func (m *Model[Y, M]) MarshalBinary() ([]byte, error) {
	if m == nil || m.chain == nil {
		return nil, learning.ErrNotFitted
	}
	a, err := m.chain.MarshalBinary()
	if err != nil {
		return nil, err
	}
	codec, ok := any(m.estimator).(encoding.BinaryMarshaler)
	if !ok {
		return nil, learning.ErrInvalidOption
	}
	b, err := codec.MarshalBinary()
	if err != nil {
		return nil, err
	}
	return modelio.Encode("pipeline.model", modelState{a, b})
}

// RestoreModel uses fresh caller-selected concrete transformers and estimator.
func RestoreModel[Y any, M interface {
	Predictor[Y]
	encoding.BinaryUnmarshaler
}](b []byte, create func() M, stages ...RestoreStage) (*Model[Y, M], error) {
	if create == nil {
		return nil, learning.ErrInvalidOption
	}
	var s modelState
	if err := modelio.Decode(b, "pipeline.model", &s); err != nil {
		return nil, err
	}
	chain, err := RestoreChain(s.Chain, stages...)
	if err != nil {
		return nil, err
	}
	m := create()
	if err = m.UnmarshalBinary(s.Estimator); err != nil {
		return nil, err
	}
	return &Model[Y, M]{chain, m}, nil
}
