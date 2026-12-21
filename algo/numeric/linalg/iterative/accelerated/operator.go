// Package accelerated runs Krylov iterations on compute-resident vectors.
// It uses existing BLAS, sparse, elementwise and reduction operations rather
// than resolving kernels or copying numerical vectors to the host.
package accelerated

import (
	"context"
	"go-toolkit/algo/numeric/linalg/iterative"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type Scalar interface{ float64 | complex128 }

// Operator computes A*x, or M^-1*x for a preconditioner, using only views
// on the selected execution device. Input and output must not overlap.
// The operator must remain fixed for one solve and not alias mutable x.
type Operator[T Scalar] interface {
	Dimension() int
	Apply(context.Context, *compute.Execution, view.Vector[T], view.Vector[T]) error
}
type ApplyFunc[T Scalar] func(context.Context, *compute.Execution, view.Vector[T], view.Vector[T]) error
type Func[T Scalar] struct {
	n  int
	fn ApplyFunc[T]
}

func NewFunc[T Scalar](n int, fn ApplyFunc[T]) (*Func[T], error) {
	if n < 1 || fn == nil {
		return nil, iterative.ErrDimension
	}
	return &Func[T]{n, fn}, nil
}
func (f *Func[T]) Dimension() int {
	if f == nil {
		return 0
	}
	return f.n
}
func (f *Func[T]) Apply(ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
	if f == nil || f.fn == nil || ctx == nil || e == nil || dst.Len() != f.n || src.Len() != f.n {
		return iterative.ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := dst.ValidateFor(e); err != nil {
		return err
	}
	if err := src.ValidateFor(e); err != nil {
		return err
	}
	if dst.MaySelfOverlap() || dst.Alias(src) != view.Disjoint {
		return vector.ErrAliasing
	}
	return f.fn(ctx, e, dst, src)
}

// Dense borrows a resident coefficient matrix for GEMV.
func Dense[T Scalar](a view.Matrix[T]) (*Func[T], error) {
	if !a.Valid() || a.Rows() != a.Cols() || a.Rows() < 1 {
		return nil, iterative.ErrDimension
	}
	ops := linalgOps[T]()
	return NewFunc(a.Rows(), func(ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
		return ops.GEMV(ctx, e, dst, a, src, T(1), T(0))
	})
}

// CSR borrows an existing host/device compute CSR matrix for SpMV.
func CSR[T Scalar](a sparse.CSRMatrix[T]) (*Func[T], error) {
	if a == nil || a.Rows() < 1 || a.Rows() != a.Cols() {
		return nil, iterative.ErrDimension
	}
	ops := sparseOps[T]()
	return NewFunc(a.Rows(), func(ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
		return ops.SpMV(ctx, e, dst, a, src, T(1), T(0))
	})
}

// Jacobi borrows a resident diagonal (not reciprocal values). The caller
// guarantees the diagonal is finite, real and strictly positive for PCG.
func Jacobi[T Scalar](diag view.Vector[T]) (*Func[T], error) {
	if !diag.Valid() || diag.Len() < 1 {
		return nil, iterative.ErrDimension
	}
	ops := elementOps[T]()
	return NewFunc(diag.Len(), func(ctx context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
		return ops.Div(ctx, e, dst, src, diag)
	})
}
func vectorOps[T Scalar]() vector.Operations[T] {
	switch any(*new(T)).(type) {
	case float64:
		return any(vector.Float64()).(vector.Operations[T])
	default:
		return any(vector.Complex128()).(vector.Operations[T])
	}
}
func linalgOps[T Scalar]() linalg.Operations[T] {
	switch any(*new(T)).(type) {
	case float64:
		return any(linalg.Float64()).(linalg.Operations[T])
	default:
		return any(linalg.Complex128()).(linalg.Operations[T])
	}
}
func sparseOps[T Scalar]() sparse.Operations[T] {
	switch any(*new(T)).(type) {
	case float64:
		return any(sparse.Float64()).(sparse.Operations[T])
	default:
		return any(sparse.Complex128()).(sparse.Operations[T])
	}
}
func elementOps[T Scalar]() elementwise.BasicOperations[T] {
	switch any(*new(T)).(type) {
	case float64:
		return any(elementwise.Float64().BasicOperations).(elementwise.BasicOperations[T])
	default:
		return any(elementwise.Complex128()).(elementwise.BasicOperations[T])
	}
}
