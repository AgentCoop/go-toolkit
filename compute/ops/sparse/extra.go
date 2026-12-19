package sparse

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type DiagonalKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], CSRMatrix[T]) error
type SolveKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], CSRMatrix[T], linalg.Triangle, bool) error

func checkOutput[T vector.Number](ctx context.Context, e *compute.Execution, d view.Vector[T], a CSRMatrix[T]) error {
	if err := validate(ctx, e, a, d); err != nil {
		return err
	}
	if d.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if d.Alias(a.ValuesView()) != view.Disjoint {
		return vector.ErrAliasing
	}
	if off, ind, ok := a.DeviceStructure(); ok && (view.Overlaps(d.Dense(), off.Dense()) || view.Overlaps(d.Dense(), ind.Dense())) {
		return vector.ErrAliasing
	}
	return nil
}
func (o Operations[T]) Diagonal(ctx context.Context, e *compute.Execution, d view.Vector[T], a CSRMatrix[T]) error {
	if err := checkOutput(ctx, e, d, a); err != nil {
		return err
	}
	if d.Len() != min(a.Rows(), a.Cols()) {
		return vector.ErrLengthMismatch
	}
	f, err := resolve(e, o.DiagonalOp, a, d)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, d, a) })
}
func (o Operations[T]) DiagonalAsync(ctx context.Context, s *compute.Stream, d view.Vector[T], a CSRMatrix[T]) error {
	e := s.Execution()
	if err := checkOutput(ctx, e, d, a); err != nil {
		return err
	}
	if d.Len() != min(a.Rows(), a.Cols()) {
		return vector.ErrLengthMismatch
	}
	f, err := resolve(e, o.DiagonalAsyncOp, a, d)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, d, a) })
}

// TRSV solves a CSR triangular system in place. A missing or zero non-unit
// diagonal returns ErrSingular before modifying x. Opposite-triangle
// entries are ignored. Checked solves are synchronous.
func (o Operations[T]) TRSV(ctx context.Context, e *compute.Execution, x view.Vector[T], a CSRMatrix[T], triangle linalg.Triangle, unit bool) error {
	if err := checkOutput(ctx, e, x, a); err != nil {
		return err
	}
	if triangle != linalg.Lower && triangle != linalg.Upper {
		return linalg.ErrTriangle
	}
	if a.Rows() != a.Cols() || x.Len() != a.Rows() {
		return vector.ErrLengthMismatch
	}
	f, err := resolve(e, o.TRSVOp, a, x)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, x, a, triangle, unit) })
}

// UpdateValuesAt modifies selected existing entries by logical NNZ index.
func (o Operations[T]) UpdateValuesAt(ctx context.Context, e *compute.Execution, a CSRMatrix[T], indices view.Vector[int32], values view.Vector[T]) error {
	if err := validate(ctx, e, a, indices, values); err != nil {
		return err
	}
	return vector.For[T]().Scatter(ctx, e, a.ValuesView(), values, indices)
}
