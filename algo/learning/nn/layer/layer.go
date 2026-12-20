// Package layer defines model-independent layer and runtime-state contracts.
package layer

import (
	"context"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/compute"
)

// Layer is an immutable specification or a model-bound implementation.
// Plan describes feature width and parameter layout; Forward preserves samples.
type Layer interface {
	Plan(in int) (out int, specs []parameter.Spec, err error)
	Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, params []ad.Tensor, training bool) (ad.Tensor, error)
}

// Factory binds model-specific non-trainable state to a fresh execution.
// The returned Stateful is owned by the model, not the reusable specification.
type Factory interface {
	Bind(context.Context, *compute.Execution, int) (Stateful, error)
}
type Stateful interface {
	Layer
	State(context.Context) ([]float64, error)
	ValidateState([]float64) error
	RestoreState(context.Context, []float64) error
	Close() error
}
