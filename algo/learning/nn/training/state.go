package training

import (
	"context"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
)

// Snapshot is detached optimizer history and its canonical configuration.
// Parameters are owned and serialized by the model.
type Snapshot struct {
	Config stochastic.Config
	State  stochastic.State
}

func (t *Trainer) Snapshot(ctx context.Context) (Snapshot, error) {
	if t == nil || t.closed || t.optimizer == nil {
		return Snapshot{}, compute.ErrClosed
	}
	s, err := t.optimizer.State(ctx)
	return Snapshot{t.optimizer.Config(), s}, err
}

func (t *Trainer) ValidateSnapshot(s Snapshot) error {
	if t == nil || t.closed || t.optimizer == nil {
		return compute.ErrClosed
	}
	if s.Config != t.optimizer.Config() {
		return learning.ErrInvalidOption
	}
	return t.optimizer.ValidateState(s.State)
}
func (t *Trainer) Restore(ctx context.Context, s Snapshot) error {
	if err := t.ValidateSnapshot(s); err != nil {
		return err
	}
	return t.optimizer.Restore(ctx, s.State)
}
