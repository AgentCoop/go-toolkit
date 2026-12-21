package iterative

import (
	"context"
	"go-toolkit/algo/numeric/linalg/operator"
	"go-toolkit/ds/matrix/sparse/csc"
	"go-toolkit/ds/matrix/sparse/csr"
	"slices"
)

// PreconditionerFactory builds numerical factors for the current matrix.
// This is useful when CSC values change between nonlinear iterations.
type PreconditionerFactory[T Scalar] func(context.Context, *csr.Matrix[T]) (operator.Operator[T], error)

// SolveCSC converts the canonical CSC matrix to CSR once, optionally builds
// a preconditioner, and solves. Use Solve directly to reuse the operator and
// preconditioner for multiple RHS vectors of an unchanged numerical matrix.
func SolveCSC[T Scalar](ctx context.Context, p *csc.Pattern, values, b []T, o Options[T], factory PreconditionerFactory[T]) (Result[T], error) {
	if ctx == nil || p == nil || p.Rows() < 1 || p.Rows() != p.Cols() || len(b) != p.Rows() || len(values) != p.NNZ() {
		return Result[T]{}, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return Result[T]{}, err
	}
	if factory != nil && o.Preconditioner != nil {
		return Result[T]{}, ErrInvalidOptions
	}
	a, err := operator.NewCSC(p, values)
	if err != nil {
		return Result[T]{}, err
	}
	if factory != nil {
		o.Preconditioner, err = factory(ctx, a.Matrix())
		if err != nil {
			return Result[T]{}, err
		}
		if o.Preconditioner == nil {
			return Result[T]{}, ErrInvalidOptions
		}
	}
	return Solve(ctx, a, b, o)
}

// CSCLinearSolver adapts an iterative method to sparse linear solver
// callbacks, including nonlinear.SparseNewtonOptions.LinearSolve for float64.
// It rebuilds numerical preconditioning for each new set of values. Failure
// or nonconvergence is returned as an error rather than accepting a poor step.
func CSCLinearSolver[T Scalar](o Options[T], factory PreconditionerFactory[T]) func(context.Context, *csc.Pattern, []T, []T) ([]T, error) {
	o.Initial = slices.Clone(o.Initial)
	return func(ctx context.Context, p *csc.Pattern, values, b []T) ([]T, error) {
		result, err := SolveCSC(ctx, p, values, b, o, factory)
		if err != nil {
			return nil, err
		}
		if !result.Converged {
			return nil, ErrNoConvergence
		}
		return result.X, nil
	}
}
