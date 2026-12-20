// Package checkpoint serializes versioned neural-network parameters and
// optional optimizer history. It never instantiates arbitrary layer code.
package checkpoint

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/nn/model"
	"go-toolkit/algo/learning/nn/parameter"
	"go-toolkit/algo/learning/nn/training"
	"go-toolkit/compute"
)

const Version = 1

var (
	ErrVersion = errors.New("nn/checkpoint: unsupported version")
	ErrLayout  = errors.New("nn/checkpoint: mismatched model layout")
	ErrTrainer = errors.New("nn/checkpoint: mismatched or missing trainer state")
	ErrFormat  = errors.New("nn/checkpoint: invalid document")
)

// Snapshot is a portable host copy. Callers must recreate the same layer
// architecture (including nonparameterized layers) before restoration.
type Snapshot struct {
	Version       int `json:"version"`
	Input, Output int
	Layout        []parameter.Info
	Values        []float64
	Optimizer     *training.Snapshot `json:"optimizer,omitempty"`
}

func Capture(ctx context.Context, m *model.Sequential, t *training.Trainer) (Snapshot, error) {
	if err := check.Context(ctx); err != nil {
		return Snapshot{}, err
	}
	if m.Execution() == nil {
		return Snapshot{}, compute.ErrClosed
	}
	if t != nil && t.Model() != m {
		return Snapshot{}, ErrTrainer
	}
	values, err := m.Parameters().Values(ctx)
	if err != nil {
		return Snapshot{}, err
	}
	s := Snapshot{Version: Version, Input: m.InputSize(), Output: m.OutputSize(), Layout: m.Parameters().Layout(), Values: values}
	if t != nil {
		o, err := t.Snapshot(ctx)
		if err != nil {
			return Snapshot{}, err
		}
		s.Optimizer = &o
	}
	return s, nil
}

// Apply fully validates version, dimensions, layout, values and optional
// optimizer state before writing. A backend failure during writes may
// leave a partially restored model; validation failures do not mutate it.
// Passing nil trainer loads weights only, ignoring any optimizer history.
func (s Snapshot) Apply(ctx context.Context, m *model.Sequential, t *training.Trainer) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if s.Version != Version {
		return ErrVersion
	}
	if m.Execution() == nil {
		return compute.ErrClosed
	}
	if s.Input != m.InputSize() || s.Output != m.OutputSize() || !slices.Equal(s.Layout, m.Parameters().Layout()) || len(s.Values) != m.Parameters().Len() {
		return ErrLayout
	}
	if err := check.Values(s.Values); err != nil {
		return err
	}
	if t != nil {
		if t.Model() != m || s.Optimizer == nil {
			return ErrTrainer
		}
		if err := t.ValidateSnapshot(*s.Optimizer); err != nil {
			return err
		}
	}
	if err := m.Parameters().Load(ctx, s.Values); err != nil {
		return err
	}
	if t != nil {
		return t.Restore(ctx, *s.Optimizer)
	}
	return nil
}

func Save(ctx context.Context, w io.Writer, m *model.Sequential, t *training.Trainer) error {
	if w == nil {
		return learning.ErrInvalidOption
	}
	s, err := Capture(ctx, m, t)
	if err != nil {
		return err
	}
	return json.NewEncoder(w).Encode(s)
}

// Load reads exactly one JSON document, rejecting unknown fields and extra
// trailing documents. Use a bounded reader for externally provided files.
func Load(ctx context.Context, r io.Reader, m *model.Sequential, t *training.Trainer) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if r == nil {
		return learning.ErrInvalidOption
	}
	d := json.NewDecoder(r)
	d.DisallowUnknownFields()
	var s Snapshot
	if err := d.Decode(&s); err != nil {
		return errors.Join(ErrFormat, err)
	}
	var extra any
	if err := d.Decode(&extra); err != io.EOF {
		return ErrFormat
	}
	return s.Apply(ctx, m, t)
}
