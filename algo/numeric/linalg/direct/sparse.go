package direct

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/cmplx"
	"slices"

	"go-toolkit/ds/matrix/sparse/csc"
)

// Scalar is the supported real or complex double-precision factorization scalar.
type Scalar interface{ float64 | complex128 }

var ErrFillLimit = errors.New("direct: sparse factor fill limit exceeded")

// SparseOptions bounds the total stored numerical entries (L and U).
// Zero MaxEntries selects a default of ten million entries.
type SparseOptions struct{ MaxEntries int }
type sparseEntry[T Scalar] struct {
	col   int
	value T
}

// SparseLU owns pivoted triangular factors. After factorization it is immutable
// and can solve any number of independent right-hand sides concurrently.
type SparseLU[T Scalar] struct {
	order        []int
	lower, upper [][]sparseEntry[T]
	diagonal     []T
	nnz          int
}

func (f *SparseLU[T]) Dimension() int { return len(f.order) }
func (f *SparseLU[T]) NNZ() int       { return f.nnz }

func scalarAbs[T Scalar](v T) float64 {
	switch x := any(v).(type) {
	case float64:
		return math.Abs(x)
	case complex128:
		return cmplx.Abs(x)
	default:
		panic("unreachable scalar")
	}
}
func scalarFinite[T Scalar](v T) bool {
	switch x := any(v).(type) {
	case float64:
		return finite(x)
	case complex128:
		return finite(real(x)) && finite(imag(x))
	default:
		return false
	}
}

// FactorSparse performs sparse Gaussian elimination with partial row pivoting.
// The canonical CSC input is immutable. Numerical fill is allocated on demand;
// no dense n*n workspace is used. This entry point uses natural column
// order; FactorSparseAnalyzed accepts a reusable symbolic permutation.
func FactorSparse[T Scalar](ctx context.Context, p *csc.Pattern, values []T, o SparseOptions) (*SparseLU[T], error) {
	if ctx == nil || p == nil || p.Rows() != p.Cols() || len(values) != p.NNZ() || o.MaxEntries < 0 {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if o.MaxEntries == 0 {
		o.MaxEntries = 10_000_000
	}
	n := p.Rows()
	f := &SparseLU[T]{order: make([]int, n), lower: make([][]sparseEntry[T], n), upper: make([][]sparseEntry[T], n), diagonal: make([]T, n)}
	rows := make([]map[int]T, n)
	cols := make([]map[int]struct{}, n)
	for i := range rows {
		rows[i] = make(map[int]T)
		cols[i] = make(map[int]struct{})
	}
	offsets, indices := p.ColumnPointers(), p.RowIndices()
	count := 0
	for col := 0; col < n; col++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for slot := offsets[col]; slot < offsets[col+1]; slot++ {
			v := values[slot]
			if !scalarFinite(v) {
				return nil, ErrNonFinite
			}
			if v == 0 {
				continue
			}
			row := indices[slot]
			rows[row][col] = v
			cols[col][row] = struct{}{}
			count++
			if count > o.MaxEntries {
				return nil, ErrFillLimit
			}
		}
	}
	// Row indices remain original throughout elimination. Only the ordered
	// list of selected pivots defines the permutation P.
	for k := 0; k < n; k++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		pivot := -1
		var biggest float64
		for row := range cols[k] {
			a := scalarAbs(rows[row][k])
			if pivot < 0 || a > biggest || (a == biggest && row < pivot) {
				pivot, biggest = row, a
			}
		}
		if pivot < 0 || biggest == 0 {
			return nil, fmt.Errorf("%w at column %d", ErrSingular, k)
		}
		pr := rows[pivot]
		d := pr[k]
		f.order[k] = pivot
		f.diagonal[k] = d
		keys := slices.Sorted(maps.Keys(pr))
		for _, j := range keys {
			if j < k {
				f.lower[k] = append(f.lower[k], sparseEntry[T]{j, pr[j]})
				continue
			}
			delete(cols[j], pivot)
			if j > k {
				f.upper[k] = append(f.upper[k], sparseEntry[T]{j, pr[j]})
			}
		}
		// Snapshot before mutating incidence sets.
		targets := slices.Sorted(maps.Keys(cols[k]))
		for _, r := range targets {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			row := rows[r]
			l := row[k] / d
			if !scalarFinite(l) {
				return nil, ErrNonFinite
			}
			delete(cols[k], r)
			if l == 0 {
				delete(row, k)
				count--
			} else {
				row[k] = l
			}
			for _, u := range f.upper[k] {
				old, exists := row[u.col]
				v := old - l*u.value
				if !scalarFinite(v) {
					return nil, ErrNonFinite
				}
				if v == 0 {
					if exists {
						delete(row, u.col)
						delete(cols[u.col], r)
						count--
					}
					continue
				}
				if !exists {
					if count >= o.MaxEntries {
						return nil, ErrFillLimit
					}
					count++
					cols[u.col][r] = struct{}{}
				}
				row[u.col] = v
			}
		}
		// Factor contents now reside in the compact triangular slices.
		rows[pivot] = nil
	}
	f.nnz = count
	return f, nil
}

// Solve returns x for A*x=b without modifying b or the factor.
func (f *SparseLU[T]) Solve(ctx context.Context, b []T) ([]T, error) {
	if f == nil || ctx == nil || len(b) != len(f.order) {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	x := make([]T, len(b))
	for i, r := range f.order {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		v := b[r]
		if !scalarFinite(v) {
			return nil, ErrNonFinite
		}
		for _, e := range f.lower[i] {
			v -= e.value * x[e.col]
		}
		if !scalarFinite(v) {
			return nil, ErrNonFinite
		}
		x[i] = v
	}
	for i := len(x) - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		v := x[i]
		for _, e := range f.upper[i] {
			v -= e.value * x[e.col]
		}
		v /= f.diagonal[i]
		if !scalarFinite(v) {
			return nil, ErrNonFinite
		}
		x[i] = v
	}
	return x, nil
}

// SolveSparse factors and solves one CSC system.
func SolveSparse[T Scalar](ctx context.Context, p *csc.Pattern, values, b []T, o SparseOptions) ([]T, error) {
	f, err := FactorSparse(ctx, p, values, o)
	if err != nil {
		return nil, err
	}
	return f.Solve(ctx, b)
}

// SparseMultiply computes A*x, retaining CSC column order. It is useful for
// residual verification independent of factorization.
func SparseMultiply[T Scalar](p *csc.Pattern, values, x []T) ([]T, error) {
	if p == nil || len(values) != p.NNZ() || len(x) != p.Cols() {
		return nil, ErrDimension
	}
	y := make([]T, p.Rows())
	cp, ri := p.ColumnPointers(), p.RowIndices()
	for j, v := range x {
		if !scalarFinite(v) {
			return nil, ErrNonFinite
		}
		for k := cp[j]; k < cp[j+1]; k++ {
			y[ri[k]] += values[k] * v
		}
	}
	for _, v := range y {
		if !scalarFinite(v) {
			return nil, ErrNonFinite
		}
	}
	return y, nil
}
