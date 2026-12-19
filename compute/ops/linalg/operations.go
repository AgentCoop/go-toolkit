package linalg

import (
	"context"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type GEMVKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Matrix[T], view.Vector[T], T, T) error
type GEMMKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Matrix[T], view.Matrix[T], T, T) error
type GERKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Vector[T], view.Vector[T], T) error

type Operations[T vector.Number] struct {
	Level3Operations[T]
	Level2Operations[T]
	TRSVOp, TRSVAsyncOp dispatch.Operation[TRSVKernel[T]]
	TRSMOp, TRSMAsyncOp dispatch.Operation[TRSMKernel[T]]
	GEMVOp, GEMVAsyncOp dispatch.Operation[GEMVKernel[T]]
	GEMMOp, GEMMAsyncOp dispatch.Operation[GEMMKernel[T]]
	GEROp, GERAsyncOp   dispatch.Operation[GERKernel[T]]
}

func define[T vector.Number](suffix string) Operations[T] {
	return Operations[T]{
		Level3Operations: defineLevel3[T](suffix),
		Level2Operations: defineLevel2[T](suffix),
		TRSVOp:           dispatch.Define[TRSVKernel[T]]("linalg.trsv." + suffix), TRSVAsyncOp: dispatch.Define[TRSVKernel[T]]("linalg.trsv.async." + suffix),
		TRSMOp: dispatch.Define[TRSMKernel[T]]("linalg.trsm." + suffix), TRSMAsyncOp: dispatch.Define[TRSMKernel[T]]("linalg.trsm.async." + suffix),
		GEMVOp: dispatch.Define[GEMVKernel[T]]("linalg.gemv." + suffix), GEMVAsyncOp: dispatch.Define[GEMVKernel[T]]("linalg.gemv.async." + suffix),
		GEMMOp: dispatch.Define[GEMMKernel[T]]("linalg.gemm." + suffix), GEMMAsyncOp: dispatch.Define[GEMMKernel[T]]("linalg.gemm.async." + suffix),
		GEROp: dispatch.Define[GERKernel[T]]("linalg.ger." + suffix), GERAsyncOp: dispatch.Define[GERKernel[T]]("linalg.ger.async." + suffix),
	}
}

var f32 = define[float32]("f32")
var f64 = define[float64]("f64")
var c64 = define[complex64]("c64")
var c128 = define[complex128]("c128")

func Float32() Operations[float32]       { return f32 }
func Float64() Operations[float64]       { return f64 }
func Complex64() Operations[complex64]   { return c64 }
func Complex128() Operations[complex128] { return c128 }

type operand interface {
	ValidateFor(*compute.Execution) error
	Descriptor() descriptor.Descriptor
}

func validate(ctx context.Context, e *compute.Execution, operands ...operand) error {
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
		if err := v.ValidateFor(e); err != nil {
			return err
		}
	}
	return nil
}
func resolve[F any](e *compute.Execution, op dispatch.Operation[F], operands ...operand) (F, error) {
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
func gemvValidate[T vector.Number](ctx context.Context, e *compute.Execution, y view.Vector[T], a view.Matrix[T], x view.Vector[T]) error {
	if err := validate(ctx, e, a, y, x); err != nil {
		return err
	}
	if a.Rows() != y.Len() || a.Cols() != x.Len() {
		return fmt.Errorf("%w: GEMV dimensions", vector.ErrLengthMismatch)
	}
	if y.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if y.Alias(x) != view.Disjoint || y.Dense().Alias(a.Dense()) != view.Disjoint {
		return vector.ErrAliasing
	}
	return nil
}

// GEMV computes y = alpha*A*x + beta*y. When beta is zero, y is not read.
func (o Operations[T]) GEMV(ctx context.Context, e *compute.Execution, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T) error {
	if err := gemvValidate(ctx, e, y, a, x); err != nil {
		return err
	}
	f, err := resolve(e, o.GEMVOp, a, y, x)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, y, a, x, alpha, beta) })
}
func (o Operations[T]) GEMVAsync(ctx context.Context, s *compute.Stream, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T) error {
	e := s.Execution()
	if err := gemvValidate(ctx, e, y, a, x); err != nil {
		return err
	}
	f, err := resolve(e, o.GEMVAsyncOp, a, y, x)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, y, a, x, alpha, beta) })
}
func gemmValidate[T vector.Number](ctx context.Context, e *compute.Execution, c, a, b view.Matrix[T]) error {
	if err := validate(ctx, e, c, a, b); err != nil {
		return err
	}
	if c.Rows() != a.Rows() || a.Cols() != b.Rows() || c.Cols() != b.Cols() {
		return fmt.Errorf("%w: GEMM dimensions", vector.ErrLengthMismatch)
	}
	if c.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if c.Alias(a) != view.Disjoint || c.Alias(b) != view.Disjoint {
		return vector.ErrAliasing
	}
	return nil
}

// GEMM computes C = alpha*A*B + beta*C.
func (o Operations[T]) GEMM(ctx context.Context, e *compute.Execution, c, a, b view.Matrix[T], alpha, beta T) error {
	if err := gemmValidate(ctx, e, c, a, b); err != nil {
		return err
	}
	f, err := resolve(e, o.GEMMOp, c, a, b)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(ctx context.Context, k compute.KernelContext) error { return f(ctx, k, c, a, b, alpha, beta) })
}
func (o Operations[T]) GEMMAsync(ctx context.Context, s *compute.Stream, c, a, b view.Matrix[T], alpha, beta T) error {
	e := s.Execution()
	if err := gemmValidate(ctx, e, c, a, b); err != nil {
		return err
	}
	f, err := resolve(e, o.GEMMAsyncOp, c, a, b)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(ctx context.Context, k compute.KernelContext) error { return f(ctx, k, c, a, b, alpha, beta) })
}
func gerValidate[T vector.Number](ctx context.Context, e *compute.Execution, a view.Matrix[T], x, y view.Vector[T]) error {
	if err := validate(ctx, e, a, x, y); err != nil {
		return err
	}
	if a.Rows() != x.Len() || a.Cols() != y.Len() {
		return vector.ErrLengthMismatch
	}
	if a.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if a.Dense().Alias(x.Dense()) != view.Disjoint || a.Dense().Alias(y.Dense()) != view.Disjoint {
		return vector.ErrAliasing
	}
	return nil
}

// GER performs an unconjugated rank-one update A += alpha*x*yᵀ.
func (o Operations[T]) GER(ctx context.Context, e *compute.Execution, a view.Matrix[T], x, y view.Vector[T], alpha T) error {
	if err := gerValidate(ctx, e, a, x, y); err != nil {
		return err
	}
	f, err := resolve(e, o.GEROp, a, x, y)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, a, x, y, alpha) })
}
func (o Operations[T]) GERAsync(ctx context.Context, s *compute.Stream, a view.Matrix[T], x, y view.Vector[T], alpha T) error {
	e := s.Execution()
	if err := gerValidate(ctx, e, a, x, y); err != nil {
		return err
	}
	f, err := resolve(e, o.GERAsyncOp, a, x, y)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, a, x, y, alpha) })
}

// GERU is the BLAS name for the unconjugated rank-one update.
func (o Operations[T]) GERU(ctx context.Context, e *compute.Execution, a view.Matrix[T], x, y view.Vector[T], alpha T) error {
	return o.GER(ctx, e, a, x, y, alpha)
}
func (o Operations[T]) GERUAsync(ctx context.Context, s *compute.Stream, a view.Matrix[T], x, y view.Vector[T], alpha T) error {
	return o.GERAsync(ctx, s, a, x, y, alpha)
}
