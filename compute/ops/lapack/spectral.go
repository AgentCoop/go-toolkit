package lapack

import (
	"context"
	"errors"
	"math"

	"go-toolkit/compute"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// JacobiOptions controls the portable iterative spectral kernels. Zero
// selects dtype-appropriate tolerance and 100 sweeps. Tolerance is relative.
type JacobiOptions struct {
	MaxSweeps int
	Tolerance float64
}

var ErrIterationOptions = errors.New("compute/lapack: invalid iteration options")

func normalizeJacobi[T vector.Number](opts JacobiOptions) (JacobiOptions, error) {
	if opts.MaxSweeps < 0 || opts.MaxSweeps > math.MaxInt32 || opts.Tolerance < 0 || opts.Tolerance >= 1 || math.IsNaN(opts.Tolerance) {
		return opts, ErrIterationOptions
	}
	if opts.MaxSweeps == 0 {
		opts.MaxSweeps = 100
	}
	if opts.Tolerance == 0 {
		switch any(*new(T)).(type) {
		case float32, complex64:
			opts.Tolerance = 8 * math.Ldexp(1, -23)
		default:
			opts.Tolerance = 8 * math.Ldexp(1, -52)
		}
	}
	return opts, nil
}

type EigenKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Matrix[T], view.Vector[float64], linalg.Triangle, JacobiOptions) error
type SVDKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Matrix[T], view.Matrix[T], view.Vector[float64], JacobiOptions) error

func (o Operations[T]) eigen(ctx context.Context, e *compute.Execution, s *compute.Stream, a, z view.Matrix[T], w view.Vector[float64], triangle linalg.Triangle, opts JacobiOptions) error {
	if !validTriangle(triangle) {
		return linalg.ErrTriangle
	}
	if a.Rows() != a.Cols() || z.Rows() != a.Rows() || z.Cols() != a.Cols() || w.Len() != a.Rows() {
		return vector.ErrLengthMismatch
	}
	opts, err := normalizeJacobi[T](opts)
	if err != nil {
		return err
	}
	return run(ctx, e, s, o.HEEVOp, func(c context.Context, k compute.KernelContext, f EigenKernel[T]) error {
		return f(c, k, a, z, w, triangle, opts)
	}, a, z, w)
}

// HEEV computes all eigenvalues of a real symmetric or complex Hermitian
// matrix, in ascending order, with orthonormal eigenvectors in columns of Z.
// Only the selected triangle is read; A is destroyed as workspace.
func (o Operations[T]) HEEV(ctx context.Context, e *compute.Execution, a, z view.Matrix[T], w view.Vector[float64], triangle linalg.Triangle, opts JacobiOptions) error {
	return o.eigen(ctx, e, nil, a, z, w, triangle, opts)
}
func (o Operations[T]) HEEVAsync(ctx context.Context, s *compute.Stream, a, z view.Matrix[T], w view.Vector[float64], triangle linalg.Triangle, opts JacobiOptions) error {
	return o.eigen(ctx, s.Execution(), s, a, z, w, triangle, opts)
}

// SYEV is the real symmetric spelling of HEEV.
func (o Operations[T]) SYEV(ctx context.Context, e *compute.Execution, a, z view.Matrix[T], w view.Vector[float64], triangle linalg.Triangle, opts JacobiOptions) error {
	return o.HEEV(ctx, e, a, z, w, triangle, opts)
}
func (o Operations[T]) SYEVAsync(ctx context.Context, s *compute.Stream, a, z view.Matrix[T], w view.Vector[float64], triangle linalg.Triangle, opts JacobiOptions) error {
	return o.HEEVAsync(ctx, s, a, z, w, triangle, opts)
}

func (o Operations[T]) svd(ctx context.Context, e *compute.Execution, s *compute.Stream, a, u, vh view.Matrix[T], sigma view.Vector[float64], opts JacobiOptions) error {
	k := min(a.Rows(), a.Cols())
	if u.Rows() != a.Rows() || u.Cols() != k || vh.Rows() != k || vh.Cols() != a.Cols() || sigma.Len() != k {
		return vector.ErrLengthMismatch
	}
	opts, err := normalizeJacobi[T](opts)
	if err != nil {
		return err
	}
	return run(ctx, e, s, o.GESVDOp, func(c context.Context, k compute.KernelContext, f SVDKernel[T]) error {
		return f(c, k, a, u, vh, sigma, opts)
	}, a, u, vh, sigma)
}

// GESVD computes a thin singular value decomposition A = U*diag(sigma)*VH.
// Values are nonnegative and descending; A is destroyed as workspace.
func (o Operations[T]) GESVD(ctx context.Context, e *compute.Execution, a, u, vh view.Matrix[T], sigma view.Vector[float64], opts JacobiOptions) error {
	return o.svd(ctx, e, nil, a, u, vh, sigma, opts)
}
func (o Operations[T]) GESVDAsync(ctx context.Context, s *compute.Stream, a, u, vh view.Matrix[T], sigma view.Vector[float64], opts JacobiOptions) error {
	return o.svd(ctx, s.Execution(), s, a, u, vh, sigma, opts)
}

// Register spectral operation tokens alongside the direct solve families.
func spectralPairs[T vector.Number](suffix string) (OperationPair[EigenKernel[T]], OperationPair[SVDKernel[T]]) {
	return pair[EigenKernel[T]]("heev", suffix), pair[SVDKernel[T]]("gesvd", suffix)
}
