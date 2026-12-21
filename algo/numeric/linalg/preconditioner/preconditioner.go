// Package preconditioner constructs reusable approximate inverse operators.
// Each Apply computes M^-1*b without modifying b. All built-in factors own
// immutable numerical storage and support independent concurrent solves.
package preconditioner

import (
	"context"
	"errors"
	"fmt"
	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/operator"
	"go-toolkit/ds/matrix/sparse/csr"
)

type Scalar interface{ float64 | complex128 }

var (
	ErrDimension           = operator.ErrDimension
	ErrNonFinite           = operator.ErrNonFinite
	ErrInvalidOptions      = errors.New("preconditioner: invalid options")
	ErrZeroPivot           = errors.New("preconditioner: zero or small pivot")
	ErrNotPositiveDefinite = errors.New("preconditioner: nonpositive Hermitian diagonal or incomplete factor pivot")
	ErrStorageLimit        = errors.New("preconditioner: block storage limit exceeded")
)

type Options struct {
	// DiagonalShift adds a finite nonnegative real shift to the diagonal of
	// the preconditioner matrix only. It never changes the original system.
	DiagonalShift float64
	// PivotTolerance is an absolute minimum pivot magnitude (default exact zero).
	PivotTolerance float64
	// MaxBlockElements limits aggregate dense BlockJacobi factor entries.
	// Zero selects ten million. It does not apply to sparse factors.
	MaxBlockElements int
}
type factorData[T Scalar] struct {
	n            int
	rp, ci, diag []int
	v            []T
}

func validateOptions(o Options) error {
	if o.DiagonalShift < 0 || o.PivotTolerance < 0 || !num.FiniteReal(o.DiagonalShift) || !num.FiniteReal(o.PivotTolerance) || o.MaxBlockElements < 0 {
		return ErrInvalidOptions
	}
	return nil
}
func copyData[T Scalar](ctx context.Context, m *csr.Matrix[T], o Options) (factorData[T], error) {
	var d factorData[T]
	if ctx == nil || m == nil || m.Rows() < 1 || m.Rows() != m.Cols() {
		return d, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return d, err
	}
	if err := validateOptions(o); err != nil {
		return d, err
	}
	d.n = m.Rows()
	d.rp, d.ci, d.v = m.Arrays()
	d.diag = make([]int, d.n)
	if !num.AllFinite(d.v) {
		return d, ErrNonFinite
	}
	for i := 0; i < d.n; i++ {
		if err := ctx.Err(); err != nil {
			return d, err
		}
		k, ok := m.Slot(i, i)
		if !ok {
			return d, fmt.Errorf("%w: missing diagonal at row %d", ErrZeroPivot, i)
		}
		d.diag[i] = k
		d.v[k] += num.FromReal[T](o.DiagonalShift)
		if !num.Finite(d.v[k]) {
			return d, ErrNonFinite
		}
	}
	return d, nil
}
func pivot[T Scalar](v T, i int, o Options) error {
	if !num.Finite(v) {
		return ErrNonFinite
	}
	if num.Abs(v) <= o.PivotTolerance {
		return fmt.Errorf("%w at row %d", ErrZeroPivot, i)
	}
	return nil
}
func positiveDiagonal[T Scalar](v T, i int, o Options) (float64, error) {
	if !num.Finite(v) {
		return 0, ErrNonFinite
	}
	d := num.Real(v)
	// A Hermitian diagonal must be real. Permit representation-level noise.
	if d <= o.PivotTolerance || abs(num.Imag(v))/d > 1e-14 {
		return 0, fmt.Errorf("%w at row %d", ErrNotPositiveDefinite, i)
	}
	return d, nil
}
func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

// Factor adapts existing exact or approximate direct factors to an operator.
type Factor[T Scalar] struct {
	f    direct.Factor[T]
	mode direct.Transpose
}

func FromFactor[T Scalar](f direct.Factor[T], mode direct.Transpose) (*Factor[T], error) {
	if f == nil || f.Dimension() < 1 || mode > direct.ConjugateTransposed {
		return nil, ErrDimension
	}
	return &Factor[T]{f, mode}, nil
}
func (f *Factor[T]) Dimension() int {
	if f == nil || f.f == nil {
		return 0
	}
	return f.f.Dimension()
}
func (f *Factor[T]) Apply(ctx context.Context, dst, src []T) error {
	if err := operator.Validate(ctx, f.Dimension(), dst, src); err != nil {
		return err
	}
	x, err := direct.Solve(ctx, f.f, src, f.mode)
	if err != nil {
		return err
	}
	if len(x) != len(dst) {
		return ErrDimension
	}
	copy(dst, x)
	return operator.Check(ctx, dst)
}
