package model

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/layer"
	"go-toolkit/compute"
)

// LayerState contains detached nontrainable runtime state, keyed by layer index.
type LayerState struct {
	Index  int
	Values []float64
}

// TrainingSeed deterministically derives the random seed for an optimizer step.
// Checkpointing the optimizer step and recreating the model seed reproduces dropout.
func (m *Sequential) TrainingSeed(step uint64) uint64 { return m.seed ^ (step * 0xd1b54a32d192ed03) }

// Seed returns the base seed used to derive training masks.
func (m *Sequential) Seed() uint64 {
	if m == nil {
		return 0
	}
	return m.seed
}

// RestoreSeed restores the checkpointed training random seed.
func (m *Sequential) RestoreSeed(seed uint64) error {
	if m.Execution() == nil {
		return compute.ErrClosed
	}
	m.seed = seed
	return nil
}
func (m *Sequential) State(ctx context.Context) ([]LayerState, error) {
	if m.Execution() == nil {
		return nil, compute.ErrClosed
	}
	var states []LayerState
	for i, p := range m.plans {
		if l, ok := p.layer.(layer.Stateful); ok {
			s, err := l.State(ctx)
			if err != nil {
				return nil, err
			}
			states = append(states, LayerState{i, s})
		}
	}
	return states, nil
}
func (m *Sequential) ValidateState(states []LayerState) error {
	if m.Execution() == nil {
		return compute.ErrClosed
	}
	j := 0
	for i, p := range m.plans {
		if l, ok := p.layer.(layer.Stateful); ok {
			if j >= len(states) || states[j].Index != i {
				return learning.ErrDimension
			}
			if err := l.ValidateState(states[j].Values); err != nil {
				return err
			}
			j++
		}
	}
	if j != len(states) {
		return learning.ErrDimension
	}
	return nil
}
func (m *Sequential) RestoreState(ctx context.Context, states []LayerState) error {
	if err := m.ValidateState(states); err != nil {
		return err
	}
	for _, s := range states {
		if err := m.plans[s.Index].layer.(layer.Stateful).RestoreState(ctx, s.Values); err != nil {
			return err
		}
	}
	return nil
}
