package decomposition

import (
	"context"
	"errors"
	"sync"

	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/lapack"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// QR owns resident compact Householder vectors and coefficients. It supports
// repeated applications of Q and full-column-rank least-squares solves.
// Close releases its allocations. Do not copy a QR.
type QR[T vector.Number] struct {
	mu     sync.RWMutex
	e      *compute.Execution
	m, n   int
	a, tau storage[T]
	packed view.Matrix[T]
	closed bool
}

func FactorQR[T vector.Number](ctx context.Context, e *compute.Execution, m, n int, a []T) (*QR[T], error) {
	if !validShape(m, n, len(a)) {
		return nil, direct.ErrDimension
	}
	if !validValues(a) {
		return nil, direct.ErrNonFinite
	}
	f := &QR[T]{e: e, m: m, n: n}
	var err error
	f.a, err = allocate(ctx, e, m*n, a)
	if err == nil {
		f.packed, err = f.a.matrix(m, n)
	}
	if err == nil {
		f.tau, err = allocate[T](ctx, e, min(m, n), nil)
	}
	if err == nil {
		err = operations[T]().GEQRF(ctx, e, f.packed, f.tau.v)
	}
	if err != nil {
		return nil, errors.Join(factorError(err), f.Close())
	}
	return f, nil
}
func (f *QR[T]) Shape() (int, int) { return f.m, f.n }
func (f *QR[T]) Close() error {
	if f == nil {
		return nil
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return nil
	}
	f.closed = true
	err := errors.Join(f.a.close(), f.tau.close())
	f.a = storage[T]{}
	f.tau = storage[T]{}
	f.packed = view.Matrix[T]{}
	return err
}

// FormQ writes full or thin Q into a caller-owned resident matrix.
func (f *QR[T]) FormQ(ctx context.Context, q view.Matrix[T]) error {
	if f == nil || ctx == nil {
		return direct.ErrDimension
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return ErrClosed
	}
	return operations[T]().ORGQR(ctx, f.e, f.packed, q, f.tau.v)
}

// ApplyQ overwrites B with op(Q)*B or B*op(Q).
func (f *QR[T]) ApplyQ(ctx context.Context, b view.Matrix[T], opts lapack.QOptions) error {
	if f == nil || ctx == nil {
		return direct.ErrDimension
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return ErrClosed
	}
	return operations[T]().ORMQR(ctx, f.e, f.packed, b, f.tau.v, opts)
}

// LeastSquares solves a tall, full-column-rank matrix against one host RHS.
// It reuses QR, not the normal equations. Rank-deficient or underdetermined
// problems require a pivoted QR/SVD or LQ solver (see compute/ops/lapack).
func (f *QR[T]) LeastSquares(ctx context.Context, b []T) ([]T, error) {
	if f == nil || ctx == nil || f.m < f.n || len(b) != f.m {
		return nil, direct.ErrDimension
	}
	if !validValues(b) {
		return nil, direct.ErrNonFinite
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return nil, ErrClosed
	}
	rhs, err := allocate(ctx, f.e, f.m, b)
	if err != nil {
		return nil, err
	}
	bm, err := rhs.matrix(f.m, 1)
	if err == nil {
		err = f.leastSquaresResident(ctx, bm)
	}
	var x []T
	if err == nil {
		x, err = rhs.read(ctx)
	}
	err = errors.Join(err, rhs.close())
	if err != nil {
		return nil, err
	}
	if !validValues(x) {
		return nil, direct.ErrNonFinite
	}
	return x[:f.n:f.n], nil
}

// LeastSquaresResident overwrites a resident m-by-nrhs RHS matrix.
// The first n rows receive X; the remaining rows store the transformed
// residual. No host transfers are performed.
func (f *QR[T]) LeastSquaresResident(ctx context.Context, b view.Matrix[T]) error {
	if f == nil || ctx == nil {
		return direct.ErrDimension
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return ErrClosed
	}
	return f.leastSquaresResident(ctx, b)
}
func (f *QR[T]) leastSquaresResident(ctx context.Context, b view.Matrix[T]) error {
	if f.m < f.n || !b.Valid() || b.Rows() != f.m {
		return direct.ErrDimension
	}
	ops := operations[T]()
	if err := ops.ORMQR(ctx, f.e, f.packed, b, f.tau.v, lapack.QOptions{Side: linalg.Left, Trans: linalg.ConjTrans}); err != nil {
		return factorError(err)
	}
	r, err := f.packed.Submatrix(0, f.n, 0, f.n)
	if err != nil {
		return err
	}
	x, err := b.Submatrix(0, f.n, 0, b.Cols())
	if err != nil {
		return err
	}
	return factorError(ops.TRTRS(ctx, f.e, r, x, linalg.TriangularOptions{Side: linalg.Left, Triangle: linalg.Upper, Diagonal: linalg.NonUnit, Trans: linalg.NoTrans}))
}
