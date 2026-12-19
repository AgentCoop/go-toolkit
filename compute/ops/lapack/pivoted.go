package lapack

import (
	"context"
	"math"

	"go-toolkit/compute"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type PivotedQRKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Vector[T], view.Vector[int64]) error
type SVDLeastSquaresKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Matrix[T], view.Matrix[T], view.Matrix[T], view.Vector[float64], float64) error
type SVDRankKernel func(context.Context, compute.KernelContext, view.Vector[float64], view.Vector[int64], float64) error

func (o Operations[T]) pivotQR(ctx context.Context, e *compute.Execution, s *compute.Stream, a view.Matrix[T], tau view.Vector[T], piv view.Vector[int64]) error {
	if tau.Len() != min(a.Rows(), a.Cols()) || piv.Len() != a.Cols() {
		return vector.ErrLengthMismatch
	}
	return run(ctx, e, s, o.GEQP3Op, func(c context.Context, k compute.KernelContext, f PivotedQRKernel[T]) error {
		return f(c, k, a, tau, piv)
	}, a, tau, piv)
}

// GEQP3 computes a column-pivoted Householder QR: A_original[:,piv]=Q*R.
// piv is an output-only zero-based permutation, not LAPACK's input/output
// fixed-column flags.
func (o Operations[T]) GEQP3(ctx context.Context, e *compute.Execution, a view.Matrix[T], tau view.Vector[T], piv view.Vector[int64]) error {
	return o.pivotQR(ctx, e, nil, a, tau, piv)
}
func (o Operations[T]) GEQP3Async(ctx context.Context, s *compute.Stream, a view.Matrix[T], tau view.Vector[T], piv view.Vector[int64]) error {
	return o.pivotQR(ctx, s.Execution(), s, a, tau, piv)
}
func rcondValue[T vector.Number](rcond float64) (float64, error) {
	if math.IsNaN(rcond) || math.IsInf(rcond, 0) {
		return 0, ErrIterationOptions
	}
	if rcond < 0 {
		switch any(*new(T)).(type) {
		case float32, complex64:
			return math.Ldexp(1, -23), nil
		default:
			return math.Ldexp(1, -52), nil
		}
	}
	return rcond, nil
}

// GELSS solves a possibly rank-deficient least-squares problem using the
// thin SVD. The caller provides all resident workspaces and a separate X.
// A is destroyed; B is read-only. Rank receives the count of singular
// values strictly larger than rcond*sigma[0]; a negative rcond selects
// machine epsilon. The routine is synchronous so a failed SVD cannot
// cause a later solution kernel to consume incomplete factors.
func (o Operations[T]) GELSS(ctx context.Context, e *compute.Execution, a, b, x, u, vh view.Matrix[T], sigma view.Vector[float64], rank view.Vector[int64], rcond float64, opts JacobiOptions) error {
	m, n := a.Rows(), a.Cols()
	k := min(m, n)
	if b.Rows() != m || x.Rows() != n || x.Cols() != b.Cols() || u.Rows() != m || u.Cols() != k || vh.Rows() != k || vh.Cols() != n || sigma.Len() != k || rank.Len() != 1 {
		return vector.ErrLengthMismatch
	}
	val, err := rcondValue[T](rcond)
	if err != nil {
		return err
	}
	if err := validate(ctx, e, a, b, x, u, vh, sigma, rank); err != nil {
		return err
	}
	if err := o.GESVD(ctx, e, a, u, vh, sigma, opts); err != nil {
		return err
	}
	if err := run(ctx, e, nil, o.SVDLeastSquaresOp, func(c context.Context, k compute.KernelContext, f SVDLeastSquaresKernel[T]) error {
		return f(c, k, u, vh, b, x, sigma, val)
	}, u, vh, b, x, sigma); err != nil {
		return err
	}
	return run(ctx, e, nil, o.SVDRankOp, func(c context.Context, k compute.KernelContext, f SVDRankKernel) error {
		return f(c, k, sigma, rank, val)
	}, sigma, rank)
}
