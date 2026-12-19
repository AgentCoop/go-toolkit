// Package scalar operates on resident typed scalar views. It reuses the
// vector and elementwise kernels, avoiding host readback.
package scalar

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type Operations[T vector.Number] struct{ v vector.Operations[T] }

func Complex64() Operations[complex64]   { return Operations[complex64]{vector.Complex64()} }
func Complex128() Operations[complex128] { return Operations[complex128]{vector.Complex128()} }

// Add updates y using x, with no implicit transfers.
func (o Operations[T]) Add(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T]) error {
	return o.v.Add(ctx, e, y.Vector(), x.Vector())
}
func (o Operations[T]) AddAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T]) error {
	return o.v.AddAsync(ctx, s, y.Vector(), x.Vector())
}

// Sub updates y using x, with no implicit transfers.
func (o Operations[T]) Sub(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T]) error {
	return o.v.Sub(ctx, e, y.Vector(), x.Vector())
}
func (o Operations[T]) SubAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T]) error {
	return o.v.SubAsync(ctx, s, y.Vector(), x.Vector())
}

// Mul updates y using x, with no implicit transfers.
func (o Operations[T]) Mul(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T]) error {
	return o.v.Mul(ctx, e, y.Vector(), x.Vector())
}
func (o Operations[T]) MulAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T]) error {
	return o.v.MulAsync(ctx, s, y.Vector(), x.Vector())
}

// Div updates y using x, with no implicit transfers.
func (o Operations[T]) Div(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T]) error {
	return o.v.Div(ctx, e, y.Vector(), x.Vector())
}
func (o Operations[T]) DivAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T]) error {
	return o.v.DivAsync(ctx, s, y.Vector(), x.Vector())
}

// Copy updates y using x, with no implicit transfers.
func (o Operations[T]) Copy(ctx context.Context, e *compute.Execution, y, x view.ScalarView[T]) error {
	return o.v.Copy(ctx, e, y.Vector(), x.Vector())
}
func (o Operations[T]) CopyAsync(ctx context.Context, s *compute.Stream, y, x view.ScalarView[T]) error {
	return o.v.CopyAsync(ctx, s, y.Vector(), x.Vector())
}
func (o Operations[T]) Fill(ctx context.Context, e *compute.Execution, y view.ScalarView[T], v T) error {
	return o.v.Fill(ctx, e, y.Vector(), v)
}
func (o Operations[T]) FillAsync(ctx context.Context, s *compute.Stream, y view.ScalarView[T], v T) error {
	return o.v.FillAsync(ctx, s, y.Vector(), v)
}
