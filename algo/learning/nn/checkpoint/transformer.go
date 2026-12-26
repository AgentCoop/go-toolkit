package checkpoint

import (
	"context"
	"encoding/json"
	"errors"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/nn/model"
	"go-toolkit/algo/learning/nn/training"
	"go-toolkit/compute"
	"io"
)

// TransformerVersion is independent from the sequential checkpoint format.
const TransformerVersion = 1

type TransformerSnapshot struct {
	Version   int                            `json:"version"`
	Model     model.TransformerSnapshot      `json:"model"`
	Optimizer *training.TokenTrainerSnapshot `json:"optimizer,omitempty"`
}

func CaptureTransformer(ctx context.Context, m *model.Transformer, t *training.TokenTrainer) (TransformerSnapshot, error) {
	if e := check.Context(ctx); e != nil {
		return TransformerSnapshot{}, e
	}
	if m.Execution() == nil {
		return TransformerSnapshot{}, compute.ErrClosed
	}
	if t != nil && t.Model() != m {
		return TransformerSnapshot{}, ErrTrainer
	}
	ms, e := m.Snapshot(ctx)
	if e != nil {
		return TransformerSnapshot{}, e
	}
	s := TransformerSnapshot{Version: TransformerVersion, Model: ms}
	if t != nil {
		ts, e := t.Snapshot(ctx)
		if e != nil {
			return TransformerSnapshot{}, e
		}
		s.Optimizer = &ts
	}
	return s, nil
}

// Apply validates all model and optimizer metadata before writes. As with
// Sequential checkpoints, backend write errors may leave partial state.
func (s TransformerSnapshot) Apply(ctx context.Context, m *model.Transformer, t *training.TokenTrainer) error {
	if e := check.Context(ctx); e != nil {
		return e
	}
	if s.Version != TransformerVersion {
		return ErrVersion
	}
	if e := m.ValidateSnapshot(s.Model); e != nil {
		return errors.Join(ErrLayout, e)
	}
	if t != nil {
		if t.Model() != m || s.Optimizer == nil {
			return ErrTrainer
		}
		if e := t.ValidateSnapshot(*s.Optimizer); e != nil {
			return errors.Join(ErrTrainer, e)
		}
	}
	if e := m.Restore(ctx, s.Model); e != nil {
		return e
	}
	if t != nil {
		return t.Restore(ctx, *s.Optimizer)
	}
	return nil
}
func SaveTransformer(ctx context.Context, w io.Writer, m *model.Transformer, t *training.TokenTrainer) error {
	if w == nil {
		return learning.ErrInvalidOption
	}
	s, e := CaptureTransformer(ctx, m, t)
	if e != nil {
		return e
	}
	return json.NewEncoder(w).Encode(s)
}

// LoadTransformer reads one versioned JSON document; bound untrusted readers.
func LoadTransformer(ctx context.Context, r io.Reader, m *model.Transformer, t *training.TokenTrainer) error {
	if e := check.Context(ctx); e != nil {
		return e
	}
	if r == nil {
		return learning.ErrInvalidOption
	}
	d := json.NewDecoder(r)
	d.DisallowUnknownFields()
	var s TransformerSnapshot
	if e := d.Decode(&s); e != nil {
		return errors.Join(ErrFormat, e)
	}
	var extra any
	if e := d.Decode(&extra); e != io.EOF {
		return ErrFormat
	}
	return s.Apply(ctx, m, t)
}
