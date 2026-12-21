// Package decomposition provides reusable, owned dense factorizations
// using the compute LAPACK operations. No numerical kernels are duplicated.
// Direct host-only algorithms are in the sibling direct package.
package decomposition

import (
	"context"
	"errors"
	"math"
	"slices"
	"sync"

	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/compute"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/lapack"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

var ErrClosed = errors.New("decomposition: factor is closed")

func operations[T vector.Number]() lapack.Operations[T] {
	switch any(*new(T)).(type) {
	case float32:
		return any(lapack.Float32()).(lapack.Operations[T])
	case float64:
		return any(lapack.Float64()).(lapack.Operations[T])
	case complex64:
		return any(lapack.Complex64()).(lapack.Operations[T])
	default:
		return any(lapack.Complex128()).(lapack.Operations[T])
	}
}

type storage[T view.Scalar] struct {
	v view.Vector[T]
	b *compute.Buffer
}

func allocate[T view.Scalar](ctx context.Context, e *compute.Execution, n int, src []T) (storage[T], error) {
	var s storage[T]
	if ctx == nil || e == nil || e.Device() == nil || n < 1 || n > math.MaxInt/view.DTypeOf[T]().Size() || src != nil && len(src) != n {
		return s, direct.ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return s, err
	}
	if e.Device().ID().Kind == device.KindCPU {
		v := make([]T, n)
		copy(v, src)
		var err error
		s.v, err = view.NewVector(e.Device(), v)
		return s, err
	}
	b, err := e.Allocate(ctx, n*view.DTypeOf[T]().Size())
	if err != nil {
		return s, err
	}
	s.b = b
	s.v, err = view.NewBufferVector[T](b, n)
	if err == nil && src != nil {
		err = transfer.Upload(ctx, s.v, src)
	}
	if err != nil {
		return storage[T]{}, errors.Join(err, b.Close())
	}
	return s, nil
}
func (s storage[T]) close() error {
	if s.b != nil {
		return s.b.Close()
	}
	return nil
}
func (s storage[T]) matrix(rows, cols int) (view.Matrix[T], error) {
	if s.b != nil {
		return view.NewBufferMatrix[T](s.b, rows, cols)
	}
	data, _ := s.v.HostStorage()
	return view.NewMatrix(s.v.Device(), data, rows, cols)
}
func (s storage[T]) read(ctx context.Context) ([]T, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if s.b != nil {
		x := make([]T, s.v.Len())
		if err := transfer.Download(ctx, x, s.v); err != nil {
			return nil, err
		}
		return x, nil
	}
	data, _ := s.v.HostStorage()
	return slices.Clone(data), nil
}
func validShape(m, n, length int) bool { return m > 0 && n > 0 && m <= math.MaxInt/n && length == m*n }
func validValues[T vector.Number](a []T) bool {
	finite := func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
	for _, v := range a {
		switch x := any(v).(type) {
		case float32:
			if !finite(float64(x)) {
				return false
			}
		case float64:
			if !finite(x) {
				return false
			}
		case complex64:
			if !finite(float64(real(x))) || !finite(float64(imag(x))) {
				return false
			}
		case complex128:
			if !finite(real(x)) || !finite(imag(x)) {
				return false
			}
		}
	}
	return true
}
func factorError(err error) error {
	switch {
	case errors.Is(err, lapack.ErrSingular):
		return errors.Join(direct.ErrSingular, err)
	case errors.Is(err, lapack.ErrNonFinite):
		return errors.Join(direct.ErrNonFinite, err)
	default:
		return err
	}
}

// SquareFactor owns a dense LU or Cholesky factor on the chosen execution
// device. Close releases its buffers. Do not copy a SquareFactor.
// Calls can share the immutable factor; RHS storage must be independent.
// The runtime must outlive the factor.
type SquareFactor[T vector.Number] struct {
	mu     sync.RWMutex
	e      *compute.Execution
	n      int
	a      storage[T]
	piv    storage[int64]
	matrix view.Matrix[T]
	chol   bool
	tri    linalg.Triangle
	closed bool
}

// FactorLU copies a row-major square matrix and invokes GETRF on CPU/CUDA.
func FactorLU[T vector.Number](ctx context.Context, e *compute.Execution, n int, a []T) (*SquareFactor[T], error) {
	return factorSquare(ctx, e, n, a, false, linalg.Lower)
}

// FactorCholesky copies a row-major matrix and invokes POTRF on the selected
// triangle. As in LAPACK, the caller guarantees symmetry/Hermitian structure.
func FactorCholesky[T vector.Number](ctx context.Context, e *compute.Execution, n int, a []T, triangle linalg.Triangle) (*SquareFactor[T], error) {
	if triangle != linalg.Lower && triangle != linalg.Upper {
		return nil, direct.ErrDimension
	}
	return factorSquare(ctx, e, n, a, true, triangle)
}
func factorSquare[T vector.Number](ctx context.Context, e *compute.Execution, n int, a []T, chol bool, tri linalg.Triangle) (*SquareFactor[T], error) {
	if !validShape(n, n, len(a)) {
		return nil, direct.ErrDimension
	}
	if !validValues(a) {
		return nil, direct.ErrNonFinite
	}
	f := &SquareFactor[T]{e: e, n: n, chol: chol, tri: tri}
	var err error
	f.a, err = allocate(ctx, e, n*n, a)
	if err == nil {
		f.matrix, err = f.a.matrix(n, n)
	}
	if err == nil && !chol {
		f.piv, err = allocate[int64](ctx, e, n, nil)
	}
	if err == nil {
		ops := operations[T]()
		if chol {
			err = ops.POTRF(ctx, e, f.matrix, tri)
		} else {
			err = ops.GETRF(ctx, e, f.matrix, f.piv.v)
		}
	}
	if err != nil {
		return nil, errors.Join(factorError(err), f.Close())
	}
	return f, nil
}
func (f *SquareFactor[T]) Dimension() int {
	if f == nil {
		return 0
	}
	return f.n
}
func (f *SquareFactor[T]) Close() error {
	if f == nil {
		return nil
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return nil
	}
	f.closed = true
	err := errors.Join(f.piv.close(), f.a.close())
	f.piv = storage[int64]{}
	f.a = storage[T]{}
	f.matrix = view.Matrix[T]{}
	return err
}
func (f *SquareFactor[T]) Solve(ctx context.Context, b []T) ([]T, error) {
	return f.solveHost(ctx, b, direct.NoTranspose)
}
func (f *SquareFactor[T]) SolveTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solveHost(ctx, b, direct.Transposed)
}
func (f *SquareFactor[T]) SolveConjTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solveHost(ctx, b, direct.ConjugateTransposed)
}
func (f *SquareFactor[T]) solveHost(ctx context.Context, b []T, mode direct.Transpose) ([]T, error) {
	if f == nil || len(b) != f.n || ctx == nil {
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
	rhs, err := allocate(ctx, f.e, f.n, b)
	if err != nil {
		return nil, err
	}
	m, err := rhs.matrix(f.n, 1)
	if err == nil {
		err = f.solveResident(ctx, m, mode)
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
	return x, nil
}

// SolveResident overwrites B on the selected device without copying the
// factor or RHS to the host. A failed operation may partially modify B.
func (f *SquareFactor[T]) SolveResident(ctx context.Context, b view.Matrix[T], mode direct.Transpose) error {
	if f == nil || f.e == nil || ctx == nil {
		return direct.ErrDimension
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return ErrClosed
	}
	return f.solveResident(ctx, b, mode)
}
func (f *SquareFactor[T]) solveResident(ctx context.Context, b view.Matrix[T], mode direct.Transpose) error {
	if !b.Valid() || b.Device() != f.e.Device() || b.Rows() != f.n || b.MaySelfOverlap() || mode > direct.ConjugateTransposed {
		return direct.ErrDimension
	}
	ops := operations[T]()
	if !f.chol {
		trans := linalg.NoTrans
		switch mode {
		case direct.Transposed:
			trans = linalg.Trans
		case direct.ConjugateTransposed:
			trans = linalg.ConjTrans
		}
		return factorError(ops.GETRS(ctx, f.e, f.matrix, b, f.piv.v, trans))
	}
	// A^H=A for a Cholesky factor. A^T=conj(A); conjugate B before
	// and after POTRS in the complex transpose case.
	if mode == direct.Transposed {
		if err := conjugateMatrix(ctx, f.e, b); err != nil {
			return err
		}
	}
	if err := ops.POTRS(ctx, f.e, f.matrix, b, f.tri); err != nil {
		return factorError(err)
	}
	if mode == direct.Transposed {
		return conjugateMatrix(ctx, f.e, b)
	}
	return nil
}
func conjugateMatrix[T vector.Number](ctx context.Context, e *compute.Execution, b view.Matrix[T]) error {
	var ops elementwise.BasicOperations[T]
	switch any(*new(T)).(type) {
	case complex64:
		ops = any(elementwise.Complex64()).(elementwise.BasicOperations[T])
	case complex128:
		ops = any(elementwise.Complex128()).(elementwise.BasicOperations[T])
	default:
		return nil
	}
	for j := 0; j < b.Cols(); j++ {
		v, err := b.Col(j)
		if err != nil {
			return err
		}
		if err = ops.Conj(ctx, e, v, v); err != nil {
			return err
		}
	}
	return nil
}
