package sparse

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type SpMVKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], CSRMatrix[T], view.Vector[T], T, T) error
type SpMMKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], CSRMatrix[T], view.Matrix[T], T, T) error
type Operations[T vector.Number] struct {
	DiagonalOp, DiagonalAsyncOp dispatch.Operation[DiagonalKernel[T]]
	TRSVOp                      dispatch.Operation[SolveKernel[T]]
	SpMVOp, SpMVAsyncOp         dispatch.Operation[SpMVKernel[T]]
	SpMMOp, SpMMAsyncOp         dispatch.Operation[SpMMKernel[T]]
}

func define[T vector.Number](suffix string) Operations[T] {
	return Operations[T]{
		DiagonalOp: dispatch.Define[DiagonalKernel[T]]("sparse.diagonal." + suffix), DiagonalAsyncOp: dispatch.Define[DiagonalKernel[T]]("sparse.diagonal.async." + suffix), TRSVOp: dispatch.Define[SolveKernel[T]]("sparse.trsv." + suffix),
		SpMVOp: dispatch.Define[SpMVKernel[T]]("sparse.spmv." + suffix), SpMVAsyncOp: dispatch.Define[SpMVKernel[T]]("sparse.spmv.async." + suffix),
		SpMMOp: dispatch.Define[SpMMKernel[T]]("sparse.spmm." + suffix), SpMMAsyncOp: dispatch.Define[SpMMKernel[T]]("sparse.spmm.async." + suffix),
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

func validate(ctx context.Context, e *compute.Execution, ops ...operand) error {
	if ctx == nil {
		return compute.ErrInvalidContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if e == nil || e.Device() == nil {
		return compute.ErrInvalidExecution
	}
	for _, op := range ops {
		if op == nil {
			return view.ErrInvalidView
		}
		if err := op.ValidateFor(e); err != nil {
			return err
		}
	}
	return nil
}
func resolve[F any](e *compute.Execution, op dispatch.Operation[F], operands ...operand) (F, error) {
	ds := make([]descriptor.Descriptor, len(operands))
	for i, a := range operands {
		ds[i] = a.Descriptor()
	}
	q := dispatch.Request{Device: e.Device().Info(), Operands: ds, Deterministic: e.Options().Deterministic}
	key, err := q.Key()
	if err != nil {
		var z F
		return z, err
	}
	return dispatch.Resolve(e.Dispatcher(), op, key, q)
}
func mvValidate[T vector.Number](ctx context.Context, e *compute.Execution, y view.Vector[T], a CSRMatrix[T], x view.Vector[T]) error {
	if err := validate(ctx, e, a, y, x); err != nil {
		return err
	}
	if y.Len() != a.Rows() || x.Len() != a.Cols() {
		return vector.ErrLengthMismatch
	}
	if y.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if y.Alias(x) != view.Disjoint || y.Alias(a.ValuesView()) != view.Disjoint {
		return vector.ErrAliasing
	}
	if off, idx, ok := a.DeviceStructure(); ok && (view.Overlaps(y.Dense(), off.Dense()) || view.Overlaps(y.Dense(), idx.Dense())) {
		return vector.ErrAliasing
	}
	return nil
}
func (o Operations[T]) SpMV(ctx context.Context, e *compute.Execution, y view.Vector[T], a CSRMatrix[T], x view.Vector[T], alpha, beta T) error {
	if err := mvValidate(ctx, e, y, a, x); err != nil {
		return err
	}
	f, err := resolve(e, o.SpMVOp, a, y, x)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, y, a, x, alpha, beta) })
}
func (o Operations[T]) SpMVAsync(ctx context.Context, s *compute.Stream, y view.Vector[T], a CSRMatrix[T], x view.Vector[T], alpha, beta T) error {
	e := s.Execution()
	if err := mvValidate(ctx, e, y, a, x); err != nil {
		return err
	}
	f, err := resolve(e, o.SpMVAsyncOp, a, y, x)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, y, a, x, alpha, beta) })
}
func mmValidate[T vector.Number](ctx context.Context, e *compute.Execution, y view.Matrix[T], a CSRMatrix[T], x view.Matrix[T]) error {
	if err := validate(ctx, e, a, y, x); err != nil {
		return err
	}
	if y.Rows() != a.Rows() || x.Rows() != a.Cols() || x.Cols() != y.Cols() {
		return vector.ErrLengthMismatch
	}
	if y.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if y.Alias(x) != view.Disjoint || y.Dense().Alias(a.ValuesView().Dense()) != view.Disjoint {
		return vector.ErrAliasing
	}
	if off, idx, ok := a.DeviceStructure(); ok && (view.Overlaps(y.Dense(), off.Dense()) || view.Overlaps(y.Dense(), idx.Dense())) {
		return vector.ErrAliasing
	}
	return nil
}
func (o Operations[T]) SpMM(ctx context.Context, e *compute.Execution, y view.Matrix[T], a CSRMatrix[T], x view.Matrix[T], alpha, beta T) error {
	if err := mmValidate(ctx, e, y, a, x); err != nil {
		return err
	}
	f, err := resolve(e, o.SpMMOp, a, y, x)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, y, a, x, alpha, beta) })
}
func (o Operations[T]) SpMMAsync(ctx context.Context, s *compute.Stream, y view.Matrix[T], a CSRMatrix[T], x view.Matrix[T], alpha, beta T) error {
	e := s.Execution()
	if err := mmValidate(ctx, e, y, a, x); err != nil {
		return err
	}
	f, err := resolve(e, o.SpMMAsyncOp, a, y, x)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, y, a, x, alpha, beta) })
}
