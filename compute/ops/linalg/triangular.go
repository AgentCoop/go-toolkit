package linalg

import (
	"context"
	"errors"

	"go-toolkit/compute"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Triangle selects the nonzero part of a triangular coefficient matrix.
type Triangle uint8

const (
	Lower Triangle = iota
	Upper
)

var ErrSingular = errors.New("compute/linalg: zero triangular diagonal")
var ErrTriangle = errors.New("compute/linalg: invalid triangle")

type TRSVKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Matrix[T], Triangle, bool) error
type TRSMKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Matrix[T], Triangle, bool) error

func trsvValidate[T vector.Number](ctx context.Context, e *compute.Execution, x view.Vector[T], a view.Matrix[T], triangle Triangle) error {
	if err := validate(ctx, e, a, x); err != nil {
		return err
	}
	if triangle != Lower && triangle != Upper {
		return ErrTriangle
	}
	if a.Rows() != a.Cols() || x.Len() != a.Rows() {
		return vector.ErrLengthMismatch
	}
	if x.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if x.Dense().Alias(a.Dense()) != view.Disjoint {
		return vector.ErrAliasing
	}
	return nil
}

// TRSV solves A*x=b in place. Unit diagonal means diagonal storage is ignored.
func (o Operations[T]) TRSV(ctx context.Context, e *compute.Execution, x view.Vector[T], a view.Matrix[T], triangle Triangle, unit bool) error {
	if err := trsvValidate(ctx, e, x, a, triangle); err != nil {
		return err
	}
	f, err := resolve(e, o.TRSVOp, a, x)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, x, a, triangle, unit) })
}
func (o Operations[T]) TRSVAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], a view.Matrix[T], triangle Triangle, unit bool) error {
	e := s.Execution()
	if err := trsvValidate(ctx, e, x, a, triangle); err != nil {
		return err
	}
	f, err := resolve(e, o.TRSVAsyncOp, a, x)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, x, a, triangle, unit) })
}
func trsmValidate[T vector.Number](ctx context.Context, e *compute.Execution, x, a view.Matrix[T], triangle Triangle) error {
	if err := validate(ctx, e, a, x); err != nil {
		return err
	}
	if triangle != Lower && triangle != Upper {
		return ErrTriangle
	}
	if a.Rows() != a.Cols() || x.Rows() != a.Rows() {
		return vector.ErrLengthMismatch
	}
	if x.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if x.Alias(a) != view.Disjoint {
		return vector.ErrAliasing
	}
	return nil
}

// TRSM solves A*X=B for all columns of X.
func (o Operations[T]) TRSM(ctx context.Context, e *compute.Execution, x, a view.Matrix[T], triangle Triangle, unit bool) error {
	if err := trsmValidate(ctx, e, x, a, triangle); err != nil {
		return err
	}
	f, err := resolve(e, o.TRSMOp, a, x)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, x, a, triangle, unit) })
}
func (o Operations[T]) TRSMAsync(ctx context.Context, s *compute.Stream, x, a view.Matrix[T], triangle Triangle, unit bool) error {
	e := s.Execution()
	if err := trsmValidate(ctx, e, x, a, triangle); err != nil {
		return err
	}
	f, err := resolve(e, o.TRSMAsyncOp, a, x)
	if err != nil {
		return err
	}
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, x, a, triangle, unit) })
}

// SYRK updates the full matrix C = alpha*A*Aᵀ + beta*C (not merely one
// triangular half). It reuses GEMM including on CUDA.
func (o Operations[T]) SYRK(ctx context.Context, e *compute.Execution, c, a view.Matrix[T], alpha, beta T) error {
	return o.GEMM(ctx, e, c, a, a.Transpose(), alpha, beta)
}
func (o Operations[T]) SYRKAsync(ctx context.Context, s *compute.Stream, c, a view.Matrix[T], alpha, beta T) error {
	return o.GEMMAsync(ctx, s, c, a, a.Transpose(), alpha, beta)
}
