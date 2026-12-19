// Package lapack defines typed dense factorizations and direct solvers.
// Operands, pivots, reflectors and outputs remain on the execution's device.
package lapack

import (
	"context"
	"errors"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

var (
	ErrSingular            = linalg.ErrSingular
	ErrNotPositiveDefinite = errors.New("compute/lapack: matrix is not positive definite")
	ErrInvalidPivot        = errors.New("compute/lapack: invalid pivot index")
	ErrRankDeficient       = errors.New("compute/lapack: rank-deficient factor")
	ErrNonFinite           = errors.New("compute/lapack: non-finite factor")
	ErrNoConvergence       = errors.New("compute/lapack: iteration did not converge")
)

// Kernel signatures are shared by CPU and accelerator providers. Factor-only
// operations pass the factor as both matrix arguments. Inverses and explicit
// Q generation take a separate destination, preserving the original factor.
type LUKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Matrix[T], view.Vector[int64], linalg.Transpose) error
type CholeskyKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Matrix[T], linalg.Triangle) error
type TriangularKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Matrix[T], linalg.TriangularOptions) error

// QOptions specifies the side and transformation when applying Q.
type QOptions struct {
	Side  linalg.Side
	Trans linalg.Transpose
}
type QRKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Matrix[T], view.Vector[T], QOptions) error

// OperationPair identifies synchronous and stream-aware implementations.
type OperationPair[F any] struct {
	Sync, Async dispatch.Operation[F]
}

func pair[F any](name, suffix string) OperationPair[F] {
	return OperationPair[F]{dispatch.Define[F]("lapack." + name + "." + suffix), dispatch.Define[F]("lapack." + name + ".async." + suffix)}
}

type Operations[T vector.Number] struct {
	GEQP3Op                                                      OperationPair[PivotedQRKernel[T]]
	SVDLeastSquaresOp                                            OperationPair[SVDLeastSquaresKernel[T]]
	SVDRankOp                                                    OperationPair[SVDRankKernel]
	HEEVOp                                                       OperationPair[EigenKernel[T]]
	GESVDOp                                                      OperationPair[SVDKernel[T]]
	GETRFOp, GETRSOp, GESVOp, GETRIOp                            OperationPair[LUKernel[T]]
	POTRFOp, POTRSOp, POSVOp, POTRIOp                            OperationPair[CholeskyKernel[T]]
	TRTRIOp                                                      OperationPair[TriangularKernel[T]]
	GEQRFOp, GELQFOp, ORGQROp, ORGLQOp, ORMQROp, ORMLQOp, GELSOp OperationPair[QRKernel[T]]
}

func define[T vector.Number](suffix string) Operations[T] {
	lu := func(n string) OperationPair[LUKernel[T]] { return pair[LUKernel[T]](n, suffix) }
	ch := func(n string) OperationPair[CholeskyKernel[T]] { return pair[CholeskyKernel[T]](n, suffix) }
	qr := func(n string) OperationPair[QRKernel[T]] { return pair[QRKernel[T]](n, suffix) }
	heev, gesvd := spectralPairs[T](suffix)
	return Operations[T]{
		HEEVOp: heev, GESVDOp: gesvd,
		GEQP3Op: pair[PivotedQRKernel[T]]("geqp3", suffix), SVDLeastSquaresOp: pair[SVDLeastSquaresKernel[T]]("svd_lstsq", suffix), SVDRankOp: pair[SVDRankKernel]("svd_rank", suffix),
		GETRFOp: lu("getrf"), GETRSOp: lu("getrs"), GESVOp: lu("gesv"), GETRIOp: lu("getri"),
		POTRFOp: ch("potrf"), POTRSOp: ch("potrs"), POSVOp: ch("posv"), POTRIOp: ch("potri"),
		TRTRIOp: pair[TriangularKernel[T]]("trtri", suffix),
		GEQRFOp: qr("geqrf"), GELQFOp: qr("gelqf"), ORGQROp: qr("orgqr"), ORGLQOp: qr("orglq"),
		ORMQROp: qr("ormqr"), ORMLQOp: qr("ormlq"), GELSOp: qr("gels"),
	}
}

var (
	f32  = define[float32]("f32")
	f64  = define[float64]("f64")
	c64  = define[complex64]("c64")
	c128 = define[complex128]("c128")
)

func Float32() Operations[float32]       { return f32 }
func Float64() Operations[float64]       { return f64 }
func Complex64() Operations[complex64]   { return c64 }
func Complex128() Operations[complex128] { return c128 }
func For[T vector.Number]() Operations[T] {
	switch any(*new(T)).(type) {
	case float32:
		return any(f32).(Operations[T])
	case float64:
		return any(f64).(Operations[T])
	case complex64:
		return any(c64).(Operations[T])
	default:
		return any(c128).(Operations[T])
	}
}

type operand interface {
	ValidateFor(*compute.Execution) error
	Descriptor() descriptor.Descriptor
	Region() view.Region
	MaySelfOverlap() bool
}

func validate(ctx context.Context, e *compute.Execution, args ...operand) error {
	if ctx == nil {
		return compute.ErrInvalidContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if e == nil || e.Device() == nil {
		return compute.ErrInvalidExecution
	}
	for _, v := range args {
		if err := v.ValidateFor(e); err != nil {
			return err
		}
	}
	// LAPACK factors and workspaces are independently addressed. Reject
	// conservative byte overlap even between different scalar dtypes.
	for i, a := range args {
		if a.MaySelfOverlap() {
			return vector.ErrOverlappingOutput
		}
		for _, b := range args[:i] {
			if a.Region().Overlaps(b.Region()) {
				return vector.ErrAliasing
			}
		}
	}
	return nil
}
func run[F any](ctx context.Context, e *compute.Execution, s *compute.Stream, p OperationPair[F], f func(context.Context, compute.KernelContext, F) error, args ...operand) error {
	if err := validate(ctx, e, args...); err != nil {
		return err
	}
	ds := make([]descriptor.Descriptor, len(args))
	for i, v := range args {
		ds[i] = v.Descriptor()
	}
	q := dispatch.Request{Device: e.Device().Info(), Operands: ds, Deterministic: e.Options().Deterministic}
	key, err := q.Key()
	if err != nil {
		return err
	}
	op := p.Sync
	if s != nil {
		op = p.Async
	}
	kernel, err := dispatch.Resolve(e.Dispatcher(), op, key, q)
	if err != nil {
		return err
	}
	call := func(c context.Context, k compute.KernelContext) error { return f(c, k, kernel) }
	if s != nil {
		return s.Submit(ctx, call)
	}
	return e.Run(ctx, call)
}
func validTrans(t linalg.Transpose) bool {
	return t == linalg.NoTrans || t == linalg.Trans || t == linalg.ConjTrans
}
func validTriangle(t linalg.Triangle) bool { return t == linalg.Lower || t == linalg.Upper }
