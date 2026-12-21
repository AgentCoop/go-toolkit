package direct

import (
	"context"
	"slices"

	"go-toolkit/algo/numeric/linalg/ordering"
	"go-toolkit/ds/matrix/permutation"
)

// AnalyzedSparseLU represents a factor of the original, unpermuted system.
// It owns numerical factors and references an immutable symbolic plan.
type AnalyzedSparseLU[T Scalar] struct {
	plan   *ordering.Plan
	factor *SparseLU[T]
}

// FactorSparseAnalyzed reuses a symbolic plan for a new set of CSC values.
// Partial pivoting is still dynamic; the plan never freezes numeric pivots.
func FactorSparseAnalyzed[T Scalar](ctx context.Context, plan *ordering.Plan, values []T, o SparseOptions) (*AnalyzedSparseLU[T], error) {
	if ctx == nil || plan == nil || plan.Source() == nil || len(values) != plan.Source().NNZ() {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	v, err := ordering.PermuteValues(plan, values)
	if err != nil {
		return nil, err
	}
	f, err := FactorSparse(ctx, plan.Pattern(), v, o)
	if err != nil {
		return nil, err
	}
	return &AnalyzedSparseLU[T]{plan, f}, nil
}

func (f *AnalyzedSparseLU[T]) Dimension() int {
	if f == nil || f.factor == nil {
		return 0
	}
	return f.factor.Dimension()
}
func (f *AnalyzedSparseLU[T]) NNZ() int             { return f.factor.NNZ() }
func (f *AnalyzedSparseLU[T]) Plan() *ordering.Plan { return f.plan }
func (f *AnalyzedSparseLU[T]) Solve(ctx context.Context, b []T) ([]T, error) {
	return f.solve(ctx, b, NoTranspose)
}
func (f *AnalyzedSparseLU[T]) SolveTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solve(ctx, b, Transposed)
}
func (f *AnalyzedSparseLU[T]) SolveConjTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solve(ctx, b, ConjugateTransposed)
}
func (f *AnalyzedSparseLU[T]) solve(ctx context.Context, b []T, mode Transpose) ([]T, error) {
	if f == nil || f.factor == nil {
		return nil, ErrDimension
	}
	if err := validateRHS(ctx, f.Dimension(), b); err != nil {
		return nil, err
	}
	r, c := f.plan.Rows(), f.plan.Cols()
	if mode != NoTranspose {
		r, c = c, r
	}
	rhs, err := permutation.Gather(r, b)
	if err != nil {
		return nil, err
	}
	y, err := Solve(ctx, f.factor, rhs, mode)
	if err != nil {
		return nil, err
	}
	return permutation.Scatter(c, y)
}

// SolveSparseAnalyzed factors and solves with a previously analyzed pattern.
func SolveSparseAnalyzed[T Scalar](ctx context.Context, plan *ordering.Plan, values, b []T, o SparseOptions) ([]T, error) {
	f, err := FactorSparseAnalyzed(ctx, plan, values, o)
	if err != nil {
		return nil, err
	}
	return f.Solve(ctx, b)
}

func (f *SparseLU[T]) SolveTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solveTransposed(ctx, b, false)
}
func (f *SparseLU[T]) SolveConjTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solveTransposed(ctx, b, true)
}
func (f *SparseLU[T]) solveTransposed(ctx context.Context, b []T, adjoint bool) ([]T, error) {
	if f == nil {
		return nil, ErrDimension
	}
	if err := validateRHS(ctx, f.Dimension(), b); err != nil {
		return nil, err
	}
	x := slices.Clone(b)
	for i := range x {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		x[i] /= conjugate(f.diagonal[i], adjoint)
		for _, e := range f.upper[i] {
			x[e.col] -= conjugate(e.value, adjoint) * x[i]
		}
	}
	for i := len(x) - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for _, e := range f.lower[i] {
			x[e.col] -= conjugate(e.value, adjoint) * x[i]
		}
	}
	y := make([]T, len(x))
	for i, r := range f.order {
		y[r] = x[i]
	}
	return checkResult(y)
}
