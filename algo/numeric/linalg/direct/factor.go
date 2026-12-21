package direct

import (
	"context"
	"math"
	"slices"
)

// Factor is an immutable reusable square linear system factorization.
// SolveTranspose and SolveConjTranspose solve against A^T and A^H,
// respectively, without modifying input vectors.
type Factor[T Scalar] interface {
	Dimension() int
	Solve(context.Context, []T) ([]T, error)
	SolveTranspose(context.Context, []T) ([]T, error)
	SolveConjTranspose(context.Context, []T) ([]T, error)
}

type Transpose uint8

const (
	NoTranspose Transpose = iota
	Transposed
	ConjugateTransposed
)

// Solve dispatches the selected orientation of an existing factor.
func Solve[T Scalar](ctx context.Context, f Factor[T], b []T, mode Transpose) ([]T, error) {
	if f == nil {
		return nil, ErrDimension
	}
	switch mode {
	case NoTranspose:
		return f.Solve(ctx, b)
	case Transposed:
		return f.SolveTranspose(ctx, b)
	case ConjugateTransposed:
		return f.SolveConjTranspose(ctx, b)
	default:
		return nil, ErrDimension
	}
}

// SolveMultiple solves an n-by-nrhs row-major RHS matrix, reusing f.
func SolveMultiple[T Scalar](ctx context.Context, f Factor[T], b []T, nrhs int, mode Transpose) ([]T, error) {
	if ctx == nil || f == nil || nrhs < 0 || mode > ConjugateTransposed || f.Dimension() < 0 {
		return nil, ErrDimension
	}
	n := f.Dimension()
	if n > 0 && nrhs > math.MaxInt/n || len(b) != n*nrhs {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	x := make([]T, len(b))
	rhs := make([]T, n)
	for k := 0; k < nrhs; k++ {
		for i := range rhs {
			rhs[i] = b[i*nrhs+k]
		}
		y, err := Solve(ctx, f, rhs, mode)
		if err != nil {
			return nil, err
		}
		if len(y) != n {
			return nil, ErrDimension
		}
		for i, v := range y {
			x[i*nrhs+k] = v
		}
	}
	return x, nil
}

func conjugate[T Scalar](v T, enabled bool) T {
	if enabled {
		if c, ok := any(v).(complex128); ok {
			return any(complex(real(c), -imag(c))).(T)
		}
	}
	return v
}
func validateRHS[T Scalar](ctx context.Context, n int, b []T) error {
	if ctx == nil || len(b) != n {
		return ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	for _, v := range b {
		if !scalarFinite(v) {
			return ErrNonFinite
		}
	}
	return nil
}
func checkResult[T Scalar](x []T) ([]T, error) {
	for _, v := range x {
		if !scalarFinite(v) {
			return nil, ErrNonFinite
		}
	}
	return x, nil
}

// DenseLU stores the combined LU and final row permutation of a row-major
// matrix. The input is copied and the factor may be shared across goroutines.
type DenseLU[T Scalar] struct {
	n     int
	lu    []T
	order []int
}

func (f *DenseLU[T]) Dimension() int {
	if f == nil {
		return 0
	}
	return f.n
}

// Pivots returns the final row permutation (not a sequence of swap indices).
func (f *DenseLU[T]) Pivots() []int { return slices.Clone(f.order) }

// Packed returns a copy of the packed unit-lower and upper triangular factors.
func (f *DenseLU[T]) Packed() []T { return slices.Clone(f.lu) }

// FactorDense factors a dense n-by-n row-major matrix with partial pivoting.
func FactorDense[T Scalar](ctx context.Context, n int, a []T) (*DenseLU[T], error) {
	if ctx == nil || n < 1 || n > math.MaxInt/n || len(a) != n*n {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	for _, v := range a {
		if !scalarFinite(v) {
			return nil, ErrNonFinite
		}
	}
	f := &DenseLU[T]{n: n, lu: slices.Clone(a), order: make([]int, n)}
	for i := range f.order {
		f.order[i] = i
	}
	lu := f.lu
	for k := 0; k < n; k++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		p := k
		for i := k + 1; i < n; i++ {
			if scalarAbs(lu[i*n+k]) > scalarAbs(lu[p*n+k]) {
				p = i
			}
		}
		if lu[p*n+k] == 0 {
			return nil, ErrSingular
		}
		if p != k {
			for j := 0; j < n; j++ {
				lu[k*n+j], lu[p*n+j] = lu[p*n+j], lu[k*n+j]
			}
			f.order[k], f.order[p] = f.order[p], f.order[k]
		}
		for i := k + 1; i < n; i++ {
			if i%64 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			l := lu[i*n+k] / lu[k*n+k]
			if !scalarFinite(l) {
				return nil, ErrNonFinite
			}
			lu[i*n+k] = l
			for j := k + 1; j < n; j++ {
				lu[i*n+j] -= l * lu[k*n+j]
				if !scalarFinite(lu[i*n+j]) {
					return nil, ErrNonFinite
				}
			}
		}
	}
	return f, nil
}

func (f *DenseLU[T]) Solve(ctx context.Context, b []T) ([]T, error) {
	if f == nil || f.n == 0 {
		return nil, ErrDimension
	}
	n := f.n
	if err := validateRHS(ctx, n, b); err != nil {
		return nil, err
	}
	x := make([]T, n)
	for i, r := range f.order {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		v := b[r]
		for j := 0; j < i; j++ {
			v -= f.lu[i*n+j] * x[j]
		}
		x[i] = v
	}
	for i := n - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for j := i + 1; j < n; j++ {
			x[i] -= f.lu[i*n+j] * x[j]
		}
		x[i] /= f.lu[i*n+i]
	}
	return checkResult(x)
}
func (f *DenseLU[T]) SolveTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solveTransposed(ctx, b, false)
}
func (f *DenseLU[T]) SolveConjTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solveTransposed(ctx, b, true)
}
func (f *DenseLU[T]) solveTransposed(ctx context.Context, b []T, adjoint bool) ([]T, error) {
	if f == nil || f.n == 0 {
		return nil, ErrDimension
	}
	n := f.n
	if err := validateRHS(ctx, n, b); err != nil {
		return nil, err
	}
	x := slices.Clone(b)
	// U^T (or U^H), then L^T (or L^H), then inverse row permutation.
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		x[i] /= conjugate(f.lu[i*n+i], adjoint)
		for j := i + 1; j < n; j++ {
			x[j] -= conjugate(f.lu[i*n+j], adjoint) * x[i]
		}
	}
	for i := n - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for j := 0; j < i; j++ {
			x[j] -= conjugate(f.lu[i*n+j], adjoint) * x[i]
		}
	}
	y := make([]T, n)
	for i, r := range f.order {
		y[r] = x[i]
	}
	return checkResult(y)
}
