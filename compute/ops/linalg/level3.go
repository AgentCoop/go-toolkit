package linalg

import (
	"context"
	"errors"

	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Side identifies the side on which a structured matrix acts.
type Side uint8

const (
	Left Side = iota
	Right
)

// Transpose selects the logical matrix operation.
type Transpose uint8

const (
	NoTrans Transpose = iota
	Trans
	ConjTrans
)

// Diagonal specifies whether triangular diagonal elements are stored or implicit.
type Diagonal uint8

const (
	NonUnit Diagonal = iota
	Unit
)

var ErrSide = errors.New("compute/linalg: invalid side")
var ErrTranspose = errors.New("compute/linalg: invalid transpose")
var ErrDiagonal = errors.New("compute/linalg: invalid diagonal")

// GEMMOptions selects the independent logical transformations of A and B.
type GEMMOptions struct{ TransA, TransB Transpose }

// SymmetricOptions selects the side and explicitly stored triangle of A.
type SymmetricOptions struct {
	Side     Side
	Triangle Triangle
}

// RankOptions selects the output triangle and input transformation.
type RankOptions struct {
	Triangle Triangle
	Trans    Transpose
}

// TriangularOptions selects the stored triangle, side, transformation and diagonal.
type TriangularOptions struct {
	Side     Side
	Triangle Triangle
	Trans    Transpose
	Diagonal Diagonal
}

// Level3Params describes the normalized operands passed to a registered
// kernel. Transposition has already been applied to the views. Triangular
// right-side operations are normalized to left-side operations on transposed
// views, including reversal of the stored triangle.
type Level3Params struct {
	Triangle               Triangle
	Side                   Side
	Diagonal               Diagonal
	ConjugateA, ConjugateB bool
}

// Level3Kernel uses dst and a, plus b for operations with two inputs.
// Single-input operations pass a as b as well; triangular operations pass
// dst as b. Scalar coefficients use the operation dtype.
type Level3Kernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Matrix[T], view.Matrix[T], T, T, Level3Params) error

type Level3Operations[T vector.Number] struct {
	GEMMExOp, GEMMExAsyncOp dispatch.Operation[Level3Kernel[T]]
	SYMMOp, SYMMAsyncOp     dispatch.Operation[Level3Kernel[T]]
	HEMMOp, HEMMAsyncOp     dispatch.Operation[Level3Kernel[T]]
	SYRKExOp, SYRKExAsyncOp dispatch.Operation[Level3Kernel[T]]
	SYR2KOp, SYR2KAsyncOp   dispatch.Operation[Level3Kernel[T]]
	HERKOp, HERKAsyncOp     dispatch.Operation[Level3Kernel[T]]
	HER2KOp, HER2KAsyncOp   dispatch.Operation[Level3Kernel[T]]
	TRMMOp, TRMMAsyncOp     dispatch.Operation[Level3Kernel[T]]
	TRSMExOp, TRSMExAsyncOp dispatch.Operation[Level3Kernel[T]]
}

func defineLevel3[T vector.Number](suffix string) Level3Operations[T] {
	op := func(name string) dispatch.Operation[Level3Kernel[T]] {
		return dispatch.Define[Level3Kernel[T]]("linalg." + name + "." + suffix)
	}
	return Level3Operations[T]{
		GEMMExOp: op("gemm_ex"), GEMMExAsyncOp: op("gemm_ex.async"),
		SYMMOp: op("symm"), SYMMAsyncOp: op("symm.async"),
		HEMMOp: op("hemm"), HEMMAsyncOp: op("hemm.async"),
		SYRKExOp: op("syrk_ex"), SYRKExAsyncOp: op("syrk_ex.async"),
		SYR2KOp: op("syr2k"), SYR2KAsyncOp: op("syr2k.async"),
		HERKOp: op("herk"), HERKAsyncOp: op("herk.async"),
		HER2KOp: op("her2k"), HER2KAsyncOp: op("her2k.async"),
		TRMMOp: op("trmm"), TRMMAsyncOp: op("trmm.async"),
		TRSMExOp: op("trsm_ex"), TRSMExAsyncOp: op("trsm_ex.async"),
	}
}

func validTriangle(t Triangle) bool { return t == Lower || t == Upper }
func validSide(s Side) bool         { return s == Left || s == Right }
func flipTriangle(t Triangle) Triangle {
	if t == Lower {
		return Upper
	}
	return Lower
}

func transposeOperand[T vector.Number](a view.Matrix[T], trans Transpose) (view.Matrix[T], bool, error) {
	switch trans {
	case NoTrans:
		return a, false, nil
	case Trans:
		return a.Transpose(), false, nil
	case ConjTrans:
		return a.Transpose(), true, nil
	default:
		return a, false, ErrTranspose
	}
}

func level3Output[T vector.Number](ctx context.Context, e *compute.Execution, dst view.Matrix[T], src ...view.Matrix[T]) error {
	if err := validate(ctx, e, dst); err != nil {
		return err
	}
	if dst.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	for _, a := range src {
		if err := validate(ctx, e, a); err != nil {
			return err
		}
		if dst.Alias(a) != view.Disjoint {
			return vector.ErrAliasing
		}
	}
	return nil
}

// level3Call keeps resolution and invocation common to synchronous and
// asynchronous methods. The operation has been fully validated before dispatch.
func level3Call[T vector.Number](ctx context.Context, e *compute.Execution, s *compute.Stream, op dispatch.Operation[Level3Kernel[T]], dst, a, b view.Matrix[T], alpha, beta T, p Level3Params) error {
	f, err := resolve(e, op, dst, a, b)
	if err != nil {
		return err
	}
	run := func(c context.Context, k compute.KernelContext) error { return f(c, k, dst, a, b, alpha, beta, p) }
	if s != nil {
		return s.Submit(ctx, run)
	}
	return e.Run(ctx, run)
}

func (o Level3Operations[T]) gemm(ctx context.Context, e *compute.Execution, s *compute.Stream, op dispatch.Operation[Level3Kernel[T]], c, a, b view.Matrix[T], alpha, beta T, opts GEMMOptions) error {
	a, ca, err := transposeOperand(a, opts.TransA)
	if err != nil {
		return err
	}
	b, cb, err := transposeOperand(b, opts.TransB)
	if err != nil {
		return err
	}
	if err = gemmValidate(ctx, e, c, a, b); err != nil {
		return err
	}
	return level3Call(ctx, e, s, op, c, a, b, alpha, beta, Level3Params{ConjugateA: ca, ConjugateB: cb})
}

// GEMMEx computes C = alpha*op(A)*op(B) + beta*C, including conjugate transpose.
func (o Level3Operations[T]) GEMMEx(ctx context.Context, e *compute.Execution, c, a, b view.Matrix[T], alpha, beta T, opts GEMMOptions) error {
	return o.gemm(ctx, e, nil, o.GEMMExOp, c, a, b, alpha, beta, opts)
}
func (o Level3Operations[T]) GEMMExAsync(ctx context.Context, s *compute.Stream, c, a, b view.Matrix[T], alpha, beta T, opts GEMMOptions) error {
	return o.gemm(ctx, s.Execution(), s, o.GEMMExAsyncOp, c, a, b, alpha, beta, opts)
}

func (o Level3Operations[T]) structured(ctx context.Context, e *compute.Execution, s *compute.Stream, op dispatch.Operation[Level3Kernel[T]], c, a, b view.Matrix[T], alpha, beta T, opts SymmetricOptions) error {
	if !validSide(opts.Side) {
		return ErrSide
	}
	if !validTriangle(opts.Triangle) {
		return ErrTriangle
	}
	if err := level3Output(ctx, e, c, a, b); err != nil {
		return err
	}
	n := c.Rows()
	if opts.Side == Right {
		n = c.Cols()
	}
	if a.Rows() != n || a.Cols() != n || b.Rows() != c.Rows() || b.Cols() != c.Cols() {
		return vector.ErrLengthMismatch
	}
	return level3Call(ctx, e, s, op, c, a, b, alpha, beta, Level3Params{Side: opts.Side, Triangle: opts.Triangle})
}

// SYMM multiplies by a symmetric matrix stored in one selected triangle.
func (o Level3Operations[T]) SYMM(ctx context.Context, e *compute.Execution, c, a, b view.Matrix[T], alpha, beta T, opts SymmetricOptions) error {
	return o.structured(ctx, e, nil, o.SYMMOp, c, a, b, alpha, beta, opts)
}
func (o Level3Operations[T]) SYMMAsync(ctx context.Context, s *compute.Stream, c, a, b view.Matrix[T], alpha, beta T, opts SymmetricOptions) error {
	return o.structured(ctx, s.Execution(), s, o.SYMMAsyncOp, c, a, b, alpha, beta, opts)
}

// HEMM multiplies by a Hermitian matrix; the stored diagonal's imaginary part is ignored.
func (o Level3Operations[T]) HEMM(ctx context.Context, e *compute.Execution, c, a, b view.Matrix[T], alpha, beta T, opts SymmetricOptions) error {
	return o.structured(ctx, e, nil, o.HEMMOp, c, a, b, alpha, beta, opts)
}
func (o Level3Operations[T]) HEMMAsync(ctx context.Context, s *compute.Stream, c, a, b view.Matrix[T], alpha, beta T, opts SymmetricOptions) error {
	return o.structured(ctx, s.Execution(), s, o.HEMMAsyncOp, c, a, b, alpha, beta, opts)
}

func (o Level3Operations[T]) rank(ctx context.Context, e *compute.Execution, s *compute.Stream, op dispatch.Operation[Level3Kernel[T]], c, a, b view.Matrix[T], alpha, beta T, opts RankOptions, hermitian bool) error {
	if !validTriangle(opts.Triangle) {
		return ErrTriangle
	}
	if view.DTypeOf[T]().IsComplex() && (hermitian && opts.Trans == Trans || !hermitian && opts.Trans == ConjTrans) {
		return ErrTranspose
	}
	a, ca, err := transposeOperand(a, opts.Trans)
	if err != nil {
		return err
	}
	b, cb, err := transposeOperand(b, opts.Trans)
	if err != nil {
		return err
	}
	if err = level3Output(ctx, e, c, a, b); err != nil {
		return err
	}
	if c.Rows() != c.Cols() || a.Rows() != c.Rows() || b.Rows() != c.Rows() || a.Cols() != b.Cols() {
		return vector.ErrLengthMismatch
	}
	return level3Call(ctx, e, s, op, c, a, b, alpha, beta, Level3Params{Triangle: opts.Triangle, ConjugateA: ca, ConjugateB: cb})
}

// SYRKEx updates only the selected triangle of C = alpha*op(A)*op(A)^T + beta*C.
func (o Level3Operations[T]) SYRKEx(ctx context.Context, e *compute.Execution, c, a view.Matrix[T], alpha, beta T, opts RankOptions) error {
	return o.rank(ctx, e, nil, o.SYRKExOp, c, a, a, alpha, beta, opts, false)
}
func (o Level3Operations[T]) SYRKExAsync(ctx context.Context, s *compute.Stream, c, a view.Matrix[T], alpha, beta T, opts RankOptions) error {
	return o.rank(ctx, s.Execution(), s, o.SYRKExAsyncOp, c, a, a, alpha, beta, opts, false)
}

// SYR2K updates the selected triangle using A*B^T + B*A^T.
func (o Level3Operations[T]) SYR2K(ctx context.Context, e *compute.Execution, c, a, b view.Matrix[T], alpha, beta T, opts RankOptions) error {
	return o.rank(ctx, e, nil, o.SYR2KOp, c, a, b, alpha, beta, opts, false)
}
func (o Level3Operations[T]) SYR2KAsync(ctx context.Context, s *compute.Stream, c, a, b view.Matrix[T], alpha, beta T, opts RankOptions) error {
	return o.rank(ctx, s.Execution(), s, o.SYR2KAsyncOp, c, a, b, alpha, beta, opts, false)
}

func realCoefficient[T vector.Number](v float64) T {
	var z T
	switch any(z).(type) {
	case float32:
		return any(float32(v)).(T)
	case float64:
		return any(v).(T)
	case complex64:
		return any(complex(float32(v), float32(0))).(T)
	case complex128:
		return any(complex(v, 0)).(T)
	default:
		panic("unsupported numeric type")
	}
}

// HERK updates a Hermitian triangle using real coefficients, clearing imaginary diagonal values.
func (o Level3Operations[T]) HERK(ctx context.Context, e *compute.Execution, c, a view.Matrix[T], alpha, beta float64, opts RankOptions) error {
	return o.rank(ctx, e, nil, o.HERKOp, c, a, a, realCoefficient[T](alpha), realCoefficient[T](beta), opts, true)
}
func (o Level3Operations[T]) HERKAsync(ctx context.Context, s *compute.Stream, c, a view.Matrix[T], alpha, beta float64, opts RankOptions) error {
	return o.rank(ctx, s.Execution(), s, o.HERKAsyncOp, c, a, a, realCoefficient[T](alpha), realCoefficient[T](beta), opts, true)
}

// HER2K updates one Hermitian triangle using alpha*A*B^H + conj(alpha)*B*A^H + beta*C.
func (o Level3Operations[T]) HER2K(ctx context.Context, e *compute.Execution, c, a, b view.Matrix[T], alpha T, beta float64, opts RankOptions) error {
	return o.rank(ctx, e, nil, o.HER2KOp, c, a, b, alpha, realCoefficient[T](beta), opts, true)
}
func (o Level3Operations[T]) HER2KAsync(ctx context.Context, s *compute.Stream, c, a, b view.Matrix[T], alpha T, beta float64, opts RankOptions) error {
	return o.rank(ctx, s.Execution(), s, o.HER2KAsyncOp, c, a, b, alpha, realCoefficient[T](beta), opts, true)
}

func (o Level3Operations[T]) triangular(ctx context.Context, e *compute.Execution, s *compute.Stream, op dispatch.Operation[Level3Kernel[T]], b, a view.Matrix[T], alpha T, opts TriangularOptions) error {
	if !validSide(opts.Side) {
		return ErrSide
	}
	if !validTriangle(opts.Triangle) {
		return ErrTriangle
	}
	if opts.Diagonal != NonUnit && opts.Diagonal != Unit {
		return ErrDiagonal
	}
	a, ca, err := transposeOperand(a, opts.Trans)
	if err != nil {
		return err
	}
	tri := opts.Triangle
	if opts.Trans != NoTrans {
		tri = flipTriangle(tri)
	}
	if opts.Side == Right {
		a, b = a.Transpose(), b.Transpose()
		tri = flipTriangle(tri)
	}
	if err := level3Output(ctx, e, b, a); err != nil {
		return err
	}
	if a.Rows() != a.Cols() || a.Rows() != b.Rows() {
		return vector.ErrLengthMismatch
	}
	return level3Call(ctx, e, s, op, b, a, b, alpha, T(0), Level3Params{Triangle: tri, Diagonal: opts.Diagonal, ConjugateA: ca})
}

// TRMM multiplies B in place by a triangular matrix on either side.
func (o Level3Operations[T]) TRMM(ctx context.Context, e *compute.Execution, b, a view.Matrix[T], alpha T, opts TriangularOptions) error {
	return o.triangular(ctx, e, nil, o.TRMMOp, b, a, alpha, opts)
}
func (o Level3Operations[T]) TRMMAsync(ctx context.Context, s *compute.Stream, b, a view.Matrix[T], alpha T, opts TriangularOptions) error {
	return o.triangular(ctx, s.Execution(), s, o.TRMMAsyncOp, b, a, alpha, opts)
}

// TRSMEx solves op(A)*X=alpha*B or X*op(A)=alpha*B in place.
// A zero alpha sets B to zero without reading A. For other alpha values,
// a zero non-unit diagonal is reported before changing B.
func (o Level3Operations[T]) TRSMEx(ctx context.Context, e *compute.Execution, b, a view.Matrix[T], alpha T, opts TriangularOptions) error {
	return o.triangular(ctx, e, nil, o.TRSMExOp, b, a, alpha, opts)
}
func (o Level3Operations[T]) TRSMExAsync(ctx context.Context, s *compute.Stream, b, a view.Matrix[T], alpha T, opts TriangularOptions) error {
	return o.triangular(ctx, s.Execution(), s, o.TRSMExAsyncOp, b, a, alpha, opts)
}
