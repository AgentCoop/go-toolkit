package scalar

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// RealOperations augments basic resident arithmetic with real transforms.
type RealOperations[T elementwise.Real] struct {
	Operations[T]
	transforms elementwise.Operations[T]
}

func Float32() RealOperations[float32] {
	return RealOperations[float32]{Operations[float32]{vector.Float32()}, elementwise.Float32()}
}
func Float64() RealOperations[float64] {
	return RealOperations[float64]{Operations[float64]{vector.Float64()}, elementwise.Float64()}
}
func (o RealOperations[T]) Abs(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T]) error {
	return o.transforms.Abs(ctx, e, y.Vector(), x.Vector())
}
func (o RealOperations[T]) AbsAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T]) error {
	return o.transforms.AbsAsync(ctx, s, y.Vector(), x.Vector())
}
func (o RealOperations[T]) Sqrt(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T]) error {
	return o.transforms.Sqrt(ctx, e, y.Vector(), x.Vector())
}
func (o RealOperations[T]) SqrtAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T]) error {
	return o.transforms.SqrtAsync(ctx, s, y.Vector(), x.Vector())
}
func (o RealOperations[T]) Exp(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T]) error {
	return o.transforms.Exp(ctx, e, y.Vector(), x.Vector())
}
func (o RealOperations[T]) ExpAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T]) error {
	return o.transforms.ExpAsync(ctx, s, y.Vector(), x.Vector())
}
func (o RealOperations[T]) Log(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T]) error {
	return o.transforms.Log(ctx, e, y.Vector(), x.Vector())
}
func (o RealOperations[T]) LogAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T]) error {
	return o.transforms.LogAsync(ctx, s, y.Vector(), x.Vector())
}
func (o RealOperations[T]) Reciprocal(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T]) error {
	return o.transforms.Reciprocal(ctx, e, y.Vector(), x.Vector())
}
func (o RealOperations[T]) ReciprocalAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T]) error {
	return o.transforms.ReciprocalAsync(ctx, s, y.Vector(), x.Vector())
}
func (o RealOperations[T]) Pow(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T], exponent T) error {
	return o.transforms.Pow(ctx, e, y.Vector(), x.Vector(), exponent)
}
func (o RealOperations[T]) PowAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T], exponent T) error {
	return o.transforms.PowAsync(ctx, s, y.Vector(), x.Vector(), exponent)
}
func (o RealOperations[T]) Clamp(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T], lo, hi T) error {
	return o.transforms.Clamp(ctx, e, y.Vector(), x.Vector(), lo, hi)
}
func (o RealOperations[T]) ClampAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T], lo, hi T) error {
	return o.transforms.ClampAsync(ctx, s, y.Vector(), x.Vector(), lo, hi)
}
