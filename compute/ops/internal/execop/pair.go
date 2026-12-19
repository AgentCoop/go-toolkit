package execop

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
)

// Pair retains separate synchronous and stream-aware dispatch tokens.
type Pair[F any] struct{ Sync, Async dispatch.Operation[F] }

func DefinePair[F any](name, suffix string) Pair[F] {
	return Pair[F]{dispatch.Define[F](name + "." + suffix), dispatch.Define[F](name + ".async." + suffix)}
}
func Invoke[F any](ctx context.Context, e *compute.Execution, s *compute.Stream, p Pair[F], fn func(context.Context, compute.KernelContext, F) error, operands ...Operand) error {
	if err := Validate(ctx, e, operands...); err != nil {
		return err
	}
	if s != nil {
		return Submit(ctx, s, p.Async, fn, operands...)
	}
	return Run(ctx, e, p.Sync, fn, operands...)
}
