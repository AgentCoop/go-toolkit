// Package execop shares validation and typed invocation for operation packages.
package execop

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
)

type Operand interface {
	ValidateFor(*compute.Execution) error
	Descriptor() descriptor.Descriptor
}

func Validate(ctx context.Context, e *compute.Execution, operands ...Operand) error {
	if ctx == nil {
		return compute.ErrInvalidContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if e == nil || e.Device() == nil {
		return compute.ErrInvalidExecution
	}
	for _, v := range operands {
		if v == nil {
			return view.ErrInvalidView
		}
		if err := v.ValidateFor(e); err != nil {
			return err
		}
	}
	return nil
}
func Resolve[F any](e *compute.Execution, op dispatch.Operation[F], operands ...Operand) (F, error) {
	ds := make([]descriptor.Descriptor, len(operands))
	for i, v := range operands {
		ds[i] = v.Descriptor()
	}
	q := dispatch.Request{Device: e.Device().Info(), Operands: ds, Deterministic: e.Options().Deterministic}
	key, err := q.Key()
	if err != nil {
		var z F
		return z, err
	}
	return dispatch.Resolve(e.Dispatcher(), op, key, q)
}
func Run[F any](ctx context.Context, e *compute.Execution, op dispatch.Operation[F], fn func(context.Context, compute.KernelContext, F) error, operands ...Operand) error {
	f, err := Resolve(e, op, operands...)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return fn(c, k, f) })
}
func Submit[F any](ctx context.Context, s *compute.Stream, op dispatch.Operation[F], fn func(context.Context, compute.KernelContext, F) error, operands ...Operand) error {
	f, err := Resolve(s.Execution(), op, operands...)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return fn(c, k, f) })
}
