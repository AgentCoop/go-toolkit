package direct

import (
	"context"
	"slices"
)

// TridiagonalLU is a reusable tridiagonal factor with adjacent row pivoting.
// It uses O(n) storage; row interchanges can introduce a second superdiagonal.
// It supports concurrent solutions in each orientation.
type TridiagonalLU[T Scalar] struct {
	dl, d, du, du2 []T
	swaps          []bool
}

func (f *TridiagonalLU[T]) Dimension() int {
	if f == nil {
		return 0
	}
	return len(f.d)
}

// FactorTridiagonal factors a matrix specified by its subdiagonal, diagonal,
// and superdiagonal. Their lengths must be n-1, n, and n-1, respectively.
// The input slices are copied. Unlike the no-pivot Thomas algorithm,
// adjacent pivoting also handles zero diagonal entries when nonsingular.
func FactorTridiagonal[T Scalar](ctx context.Context, lower, diagonal, upper []T) (*TridiagonalLU[T], error) {
	n := len(diagonal)
	if ctx == nil || n < 1 || len(lower) != n-1 || len(upper) != n-1 {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	for _, a := range [][]T{lower, diagonal, upper} {
		for _, v := range a {
			if !scalarFinite(v) {
				return nil, ErrNonFinite
			}
		}
	}
	f := &TridiagonalLU[T]{dl: slices.Clone(lower), d: slices.Clone(diagonal), du: slices.Clone(upper), du2: make([]T, max(0, n-2)), swaps: make([]bool, n-1)}
	for i := 0; i < n-1; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if scalarAbs(f.d[i]) >= scalarAbs(f.dl[i]) {
			if f.d[i] == 0 {
				return nil, ErrSingular
			}
			l := f.dl[i] / f.d[i]
			f.dl[i] = l
			f.d[i+1] -= l * f.du[i]
		} else {
			l := f.d[i] / f.dl[i]
			f.d[i] = f.dl[i]
			f.dl[i] = l
			temp := f.du[i]
			f.du[i] = f.d[i+1]
			f.d[i+1] = temp - l*f.d[i+1]
			if i < n-2 {
				f.du2[i] = f.du[i+1]
				f.du[i+1] = -l * f.du[i+1]
			}
			f.swaps[i] = true
		}
		if !scalarFinite(f.dl[i]) || !scalarFinite(f.d[i+1]) || i < n-2 && !scalarFinite(f.du[i+1]) {
			return nil, ErrNonFinite
		}
	}
	if f.d[n-1] == 0 {
		return nil, ErrSingular
	}
	return f, nil
}

func (f *TridiagonalLU[T]) Solve(ctx context.Context, b []T) ([]T, error) {
	if f == nil || f.Dimension() == 0 {
		return nil, ErrDimension
	}
	n := f.Dimension()
	if err := validateRHS(ctx, n, b); err != nil {
		return nil, err
	}
	x := slices.Clone(b)
	for i, l := range f.dl {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if f.swaps[i] {
			x[i], x[i+1] = x[i+1], x[i]-l*x[i+1]
		} else {
			x[i+1] -= l * x[i]
		}
	}
	for i := n - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if i < n-1 {
			x[i] -= f.du[i] * x[i+1]
		}
		if i < n-2 {
			x[i] -= f.du2[i] * x[i+2]
		}
		x[i] /= f.d[i]
	}
	return checkResult(x)
}
func (f *TridiagonalLU[T]) SolveTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solveTransposed(ctx, b, false)
}
func (f *TridiagonalLU[T]) SolveConjTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solveTransposed(ctx, b, true)
}
func (f *TridiagonalLU[T]) solveTransposed(ctx context.Context, b []T, adjoint bool) ([]T, error) {
	if f == nil || f.Dimension() == 0 {
		return nil, ErrDimension
	}
	n := f.Dimension()
	if err := validateRHS(ctx, n, b); err != nil {
		return nil, err
	}
	x := slices.Clone(b)
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if i > 0 {
			x[i] -= conjugate(f.du[i-1], adjoint) * x[i-1]
		}
		if i > 1 {
			x[i] -= conjugate(f.du2[i-2], adjoint) * x[i-2]
		}
		x[i] /= conjugate(f.d[i], adjoint)
	}
	for i := n - 2; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		l := conjugate(f.dl[i], adjoint)
		if f.swaps[i] {
			x[i], x[i+1] = x[i+1], x[i]-l*x[i+1]
		} else {
			x[i] -= l * x[i+1]
		}
	}
	return checkResult(x)
}
