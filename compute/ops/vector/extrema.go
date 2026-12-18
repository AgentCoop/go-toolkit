package vector

import (
	"context"
	"errors"

	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
)

// ErrEmptyReduction indicates that an extremum is undefined for an empty vector.
var ErrEmptyReduction = errors.New("compute/ops/vector: empty extrema reduction")

// ExtremaKernel returns the value and first matching logical index. Only
// ordered real types are registered; NaN takes precedence and ties use the
// smallest logical index. Complex extrema are unsupported.
type ExtremaKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T]) (T, int, error)
type extremum[T Number] struct {
	value T
	index int
}

func (o Operations[T]) extreme(ctx context.Context, e *compute.Execution, x view.Vector[T], op dispatch.Operation[ExtremaKernel[T]]) (extremum[T], error) {
	if err := validate(ctx, e, false, x); err != nil {
		return extremum[T]{}, err
	}
	if x.Len() == 0 {
		return extremum[T]{}, ErrEmptyReduction
	}
	return execute(ctx, e, op, func(c context.Context, k compute.KernelContext, f ExtremaKernel[T]) (extremum[T], error) {
		v, i, err := f(c, k, x)
		return extremum[T]{v, i}, err
	}, x)
}
func (o Operations[T]) Min(ctx context.Context, e *compute.Execution, x view.Vector[T]) (T, error) {
	v, err := o.extreme(ctx, e, x, o.MinOp)
	return v.value, err
}
func (o Operations[T]) Max(ctx context.Context, e *compute.Execution, x view.Vector[T]) (T, error) {
	v, err := o.extreme(ctx, e, x, o.MaxOp)
	return v.value, err
}
func (o Operations[T]) ArgMin(ctx context.Context, e *compute.Execution, x view.Vector[T]) (int, error) {
	v, err := o.extreme(ctx, e, x, o.MinOp)
	return v.index, err
}
func (o Operations[T]) ArgMax(ctx context.Context, e *compute.Execution, x view.Vector[T]) (int, error) {
	v, err := o.extreme(ctx, e, x, o.MaxOp)
	return v.index, err
}
