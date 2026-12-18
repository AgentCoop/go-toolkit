// Package plan provides immutable reusable host-side stream submission plans.
// It does not claim native CUDA Graph capture or automatic fusion.
package plan

import (
	"context"
	"fmt"
	"slices"

	"go-toolkit/compute"
	"go-toolkit/compute/stream"
)

// Step submits work to a stream. It must not synchronously wait for already
// submitted work unless the caller deliberately requests a host boundary.
type Step func(context.Context, *compute.Stream) error

type Plan struct {
	device  *compute.Device
	options compute.ExecutionOptions
	steps   []Step
}

func New(e *compute.Execution, steps ...Step) (*Plan, error) {
	if e == nil || e.Device() == nil {
		return nil, compute.ErrInvalidExecution
	}
	if err := e.Device().Validate(); err != nil {
		return nil, err
	}
	for i, step := range steps {
		if step == nil {
			return nil, fmt.Errorf("compute/plan: nil step %d", i)
		}
	}
	return &Plan{device: e.Device(), options: e.Options(), steps: slices.Clone(steps)}, nil
}

// Submit replays the steps in order. If a submission fails, already accepted
// steps remain valid and are not rolled back.
func (p *Plan) Submit(ctx context.Context, s *compute.Stream) error {
	if p == nil || s.Device() != p.device || s.Execution().Options() != p.options {
		return compute.ErrInvalidExecution
	}
	if ctx == nil {
		return compute.ErrInvalidContext
	}
	for i, step := range p.steps {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := step(ctx, s); err != nil {
			return fmt.Errorf("compute/plan: step %d: %w", i, err)
		}
	}
	return nil
}
func (p *Plan) Record(ctx context.Context, s *compute.Stream) (stream.Event, error) {
	if err := p.Submit(ctx, s); err != nil {
		return nil, err
	}
	return s.Record(ctx)
}
