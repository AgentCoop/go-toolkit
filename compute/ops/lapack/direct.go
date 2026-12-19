package lapack

import (
	"context"

	"go-toolkit/compute"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func (o Operations[T]) lu(ctx context.Context, e *compute.Execution, s *compute.Stream, p OperationPair[LUKernel[T]], a, b view.Matrix[T], piv view.Vector[int64], trans linalg.Transpose, mode int) error {
	if !validTrans(trans) {
		return linalg.ErrTranspose
	}
	if piv.Len() != min(a.Rows(), a.Cols()) {
		return vector.ErrLengthMismatch
	}
	args := []operand{a, piv}
	if mode != 0 {
		if a.Rows() != a.Cols() || b.Rows() != a.Rows() || (mode == 2 && b.Cols() != a.Cols()) {
			return vector.ErrLengthMismatch
		}
		args = []operand{a, b, piv}
	}
	return run(ctx, e, s, p, func(c context.Context, k compute.KernelContext, f LUKernel[T]) error {
		return f(c, k, a, b, piv, trans)
	}, args...)
}
func (o Operations[T]) cholesky(ctx context.Context, e *compute.Execution, s *compute.Stream, p OperationPair[CholeskyKernel[T]], a, b view.Matrix[T], tri linalg.Triangle, mode int) error {
	if !validTriangle(tri) {
		return linalg.ErrTriangle
	}
	if a.Rows() != a.Cols() {
		return vector.ErrLengthMismatch
	}
	args := []operand{a}
	if mode != 0 {
		if b.Rows() != a.Rows() || (mode == 2 && b.Cols() != a.Cols()) {
			return vector.ErrLengthMismatch
		}
		args = append(args, b)
	}
	return run(ctx, e, s, p, func(c context.Context, k compute.KernelContext, f CholeskyKernel[T]) error { return f(c, k, a, b, tri) }, args...)
}
func (o Operations[T]) triangularInverse(ctx context.Context, e *compute.Execution, s *compute.Stream, a, out view.Matrix[T], opts linalg.TriangularOptions) error {
	if !validTriangle(opts.Triangle) {
		return linalg.ErrTriangle
	}
	if opts.Diagonal != linalg.Unit && opts.Diagonal != linalg.NonUnit {
		return linalg.ErrDiagonal
	}
	if !validTrans(opts.Trans) {
		return linalg.ErrTranspose
	}
	if opts.Side != linalg.Left {
		return linalg.ErrSide
	}
	if a.Rows() != a.Cols() || out.Rows() != a.Rows() || out.Cols() != a.Cols() {
		return vector.ErrLengthMismatch
	}
	return run(ctx, e, s, o.TRTRIOp, func(c context.Context, k compute.KernelContext, f TriangularKernel[T]) error {
		return f(c, k, a, out, opts)
	}, a, out)
}

// GETRF computes rectangular LU with partial row pivoting. Pivots are zero-based row indices.
func (o Operations[T]) GETRF(ctx context.Context, e *compute.Execution, a view.Matrix[T], piv view.Vector[int64]) error {
	return o.lu(ctx, e, nil, o.GETRFOp, a, a, piv, linalg.NoTrans, 0)
}

// GETRFAsync submits GETRF to the stream.
func (o Operations[T]) GETRFAsync(ctx context.Context, s *compute.Stream, a view.Matrix[T], piv view.Vector[int64]) error {
	return o.lu(ctx, s.Execution(), s, o.GETRFOp, a, a, piv, linalg.NoTrans, 0)
}

// GETRS solves op(A)*X=B using a square LU factor; B is overwritten with X.
func (o Operations[T]) GETRS(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], piv view.Vector[int64], trans linalg.Transpose) error {
	return o.lu(ctx, e, nil, o.GETRSOp, a, b, piv, trans, 1)
}

// GETRSAsync submits GETRS to the stream.
func (o Operations[T]) GETRSAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], piv view.Vector[int64], trans linalg.Transpose) error {
	return o.lu(ctx, s.Execution(), s, o.GETRSOp, a, b, piv, trans, 1)
}

// GESV factors square A and solves A*X=B in one submitted operation.
func (o Operations[T]) GESV(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], piv view.Vector[int64]) error {
	return o.lu(ctx, e, nil, o.GESVOp, a, b, piv, linalg.NoTrans, 1)
}

// GESVAsync submits GESV to the stream.
func (o Operations[T]) GESVAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], piv view.Vector[int64]) error {
	return o.lu(ctx, s.Execution(), s, o.GESVOp, a, b, piv, linalg.NoTrans, 1)
}

// GETRI forms the full inverse from a square LU factor into a disjoint output.
func (o Operations[T]) GETRI(ctx context.Context, e *compute.Execution, a, out view.Matrix[T], piv view.Vector[int64]) error {
	return o.lu(ctx, e, nil, o.GETRIOp, a, out, piv, linalg.NoTrans, 2)
}

// GETRIAsync submits GETRI to the stream.
func (o Operations[T]) GETRIAsync(ctx context.Context, s *compute.Stream, a, out view.Matrix[T], piv view.Vector[int64]) error {
	return o.lu(ctx, s.Execution(), s, o.GETRIOp, a, out, piv, linalg.NoTrans, 2)
}

// POTRF factors the selected triangle of a Hermitian positive-definite matrix.
func (o Operations[T]) POTRF(ctx context.Context, e *compute.Execution, a view.Matrix[T], tri linalg.Triangle) error {
	return o.cholesky(ctx, e, nil, o.POTRFOp, a, a, tri, 0)
}

// POTRFAsync submits POTRF to the stream.
func (o Operations[T]) POTRFAsync(ctx context.Context, s *compute.Stream, a view.Matrix[T], tri linalg.Triangle) error {
	return o.cholesky(ctx, s.Execution(), s, o.POTRFOp, a, a, tri, 0)
}

// POTRS solves a positive-definite system with the Cholesky factor.
func (o Operations[T]) POTRS(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], tri linalg.Triangle) error {
	return o.cholesky(ctx, e, nil, o.POTRSOp, a, b, tri, 1)
}

// POTRSAsync submits POTRS to the stream.
func (o Operations[T]) POTRSAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], tri linalg.Triangle) error {
	return o.cholesky(ctx, s.Execution(), s, o.POTRSOp, a, b, tri, 1)
}

// POSV factors and solves a positive-definite system in one submitted operation.
func (o Operations[T]) POSV(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], tri linalg.Triangle) error {
	return o.cholesky(ctx, e, nil, o.POSVOp, a, b, tri, 1)
}

// POSVAsync submits POSV to the stream.
func (o Operations[T]) POSVAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], tri linalg.Triangle) error {
	return o.cholesky(ctx, s.Execution(), s, o.POSVOp, a, b, tri, 1)
}

// POTRI forms a full inverse from the Cholesky factor into disjoint output.
func (o Operations[T]) POTRI(ctx context.Context, e *compute.Execution, a, out view.Matrix[T], tri linalg.Triangle) error {
	return o.cholesky(ctx, e, nil, o.POTRIOp, a, out, tri, 2)
}

// POTRIAsync submits POTRI to the stream.
func (o Operations[T]) POTRIAsync(ctx context.Context, s *compute.Stream, a, out view.Matrix[T], tri linalg.Triangle) error {
	return o.cholesky(ctx, s.Execution(), s, o.POTRIOp, a, out, tri, 2)
}

// TRTRI forms the inverse of op(A) in disjoint output; unstored entries are zero.
func (o Operations[T]) TRTRI(ctx context.Context, e *compute.Execution, a, out view.Matrix[T], opts linalg.TriangularOptions) error {
	return o.triangularInverse(ctx, e, nil, a, out, opts)
}

// TRTRIAsync submits TRTRI to the stream.
func (o Operations[T]) TRTRIAsync(ctx context.Context, s *compute.Stream, a, out view.Matrix[T], opts linalg.TriangularOptions) error {
	return o.triangularInverse(ctx, s.Execution(), s, a, out, opts)
}

// TRTRS solves op(A)*X=B with a triangular coefficient matrix.
func (o Operations[T]) TRTRS(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], opts linalg.TriangularOptions) error {
	if opts.Side != linalg.Left {
		return linalg.ErrSide
	}
	return linalgFor[T]().TRSMEx(ctx, e, b, a, T(1), opts)
}
func (o Operations[T]) TRTRSAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], opts linalg.TriangularOptions) error {
	if opts.Side != linalg.Left {
		return linalg.ErrSide
	}
	return linalgFor[T]().TRSMExAsync(ctx, s, b, a, T(1), opts)
}
func linalgFor[T vector.Number]() linalg.Operations[T] {
	switch any(*new(T)).(type) {
	case float32:
		return any(linalg.Float32()).(linalg.Operations[T])
	case float64:
		return any(linalg.Float64()).(linalg.Operations[T])
	case complex64:
		return any(linalg.Complex64()).(linalg.Operations[T])
	default:
		return any(linalg.Complex128()).(linalg.Operations[T])
	}
}
