// Package scaling implements real positive diagonal equilibration for
// dense and CSC real/complex matrices.
package scaling

import (
	"context"
	"math"
	"math/cmplx"
	"slices"

	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/ds/matrix/sparse/csc"
)

type Method uint8

const (
	// MaxNorm performs row then column maximum norm equilibration.
	MaxNorm Method = iota
	// Ruiz iteratively balances both dimensions using inverse square roots.
	Ruiz
)

type Options struct {
	Method Method
	// Iterations is the maximum number of Ruiz sweeps (default 10).
	Iterations int
	// Tolerance bounds the deviation of nonzero max norms from one (default .05).
	Tolerance float64
}

type Stats struct {
	Iterations         int
	ZeroRows, ZeroCols int
	MaxDeviation       float64
	Converged          bool
}

// Scaling represents A'=Dr*A*Dc. Rows and Cols return defensive copies.
type Scaling struct {
	rows, cols []float64
	stats      Stats
}

func (s *Scaling) Rows() []float64 { return slices.Clone(s.rows) }
func (s *Scaling) Cols() []float64 { return slices.Clone(s.cols) }
func (s *Scaling) Stats() Stats    { return s.stats }

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }
func abs[T direct.Scalar](v T) float64 {
	switch x := any(v).(type) {
	case float64:
		return math.Abs(x)
	case complex128:
		return cmplx.Abs(x)
	}
	panic("unreachable")
}

// scaleReal avoids an overflowing or underflowing intermediate product
// when the two scaling factors have opposite exponents.
func scaleReal(x, r, c float64) float64 {
	m, e := math.Frexp(x)
	mr, er := math.Frexp(r)
	mc, ec := math.Frexp(c)
	return math.Ldexp(m*mr*mc, e+er+ec)
}
func scaled[T direct.Scalar](v T, r, c float64) T {
	switch x := any(v).(type) {
	case float64:
		return any(scaleReal(x, r, c)).(T)
	case complex128:
		return any(complex(scaleReal(real(x), r, c), scaleReal(imag(x), r, c))).(T)
	}
	panic("unreachable")
}
func allFinite[T direct.Scalar](v T) bool {
	switch x := any(v).(type) {
	case float64:
		return finite(x)
	case complex128:
		return finite(real(x)) && finite(imag(x))
	}
	return false
}

type visit[T direct.Scalar] func(func(i, j int, v T)) error

func dense[T direct.Scalar](ctx context.Context, m, n int, a []T) (visit[T], error) {
	if ctx == nil || m < 0 || n < 0 || m > 0 && n > math.MaxInt/m || len(a) != m*n {
		return nil, direct.ErrDimension
	}
	return func(fn func(i, j int, v T)) error {
		for i := 0; i < m; i++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			for j := 0; j < n; j++ {
				fn(i, j, a[i*n+j])
			}
		}
		return ctx.Err()
	}, nil
}
func sparse[T direct.Scalar](ctx context.Context, p *csc.Pattern, v []T) (visit[T], error) {
	if ctx == nil || p == nil || len(v) != p.NNZ() {
		return nil, direct.ErrDimension
	}
	cp, ri := p.ColumnPointers(), p.RowIndices()
	return func(fn func(i, j int, v T)) error {
		for j := 0; j < p.Cols(); j++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			for k := cp[j]; k < cp[j+1]; k++ {
				fn(ri[k], j, v[k])
			}
		}
		return ctx.Err()
	}, nil
}

// EquilibrateDense determines scaling for an m-by-n row-major matrix.
func EquilibrateDense[T direct.Scalar](ctx context.Context, m, n int, a []T, o Options) (*Scaling, error) {
	each, err := dense(ctx, m, n, a)
	if err != nil {
		return nil, err
	}
	return equilibrate(m, n, each, o)
}

// EquilibrateSparse determines scaling without converting CSC to dense.
func EquilibrateSparse[T direct.Scalar](ctx context.Context, p *csc.Pattern, v []T, o Options) (*Scaling, error) {
	each, err := sparse(ctx, p, v)
	if err != nil {
		return nil, err
	}
	return equilibrate(p.Rows(), p.Cols(), each, o)
}
func equilibrate[T direct.Scalar](m, n int, each visit[T], o Options) (*Scaling, error) {
	if o.Method > Ruiz || o.Iterations < 0 || o.Tolerance < 0 || !finite(o.Tolerance) {
		return nil, direct.ErrDimension
	}
	if o.Iterations == 0 {
		o.Iterations = 10
	}
	if o.Tolerance == 0 {
		o.Tolerance = .05
	}
	s := &Scaling{rows: make([]float64, m), cols: make([]float64, n)}
	for i := range s.rows {
		s.rows[i] = 1
	}
	for j := range s.cols {
		s.cols[j] = 1
	}
	r, c := make([]float64, m), make([]float64, n)
	norms := func() error {
		clear(r)
		clear(c)
		valid := true
		err := each(func(i, j int, v T) {
			z := abs(scaled(v, s.rows[i], s.cols[j]))
			if !finite(z) {
				valid = false
				return
			}
			r[i] = max(r[i], z)
			c[j] = max(c[j], z)
		})
		if err != nil {
			return err
		}
		if !valid {
			return direct.ErrNonFinite
		}
		return nil
	}
	update := func(factors, norm []float64, sqrt bool) {
		for i, v := range norm {
			if v == 0 {
				continue
			}
			if sqrt {
				v = math.Sqrt(v)
			}
			f := factors[i] / v
			if math.IsInf(f, 0) {
				f = math.MaxFloat64
			}
			if f == 0 {
				f = math.SmallestNonzeroFloat64
			}
			factors[i] = f
		}
	}
	if err := norms(); err != nil {
		return nil, err
	}
	for _, v := range r {
		if v == 0 {
			s.stats.ZeroRows++
		}
	}
	for _, v := range c {
		if v == 0 {
			s.stats.ZeroCols++
		}
	}
	if o.Method == MaxNorm {
		o.Iterations = 1
	}
	for k := 0; k < o.Iterations; k++ {
		update(s.rows, r, o.Method == Ruiz)
		if o.Method == MaxNorm {
			if err := norms(); err != nil {
				return nil, err
			}
		}
		update(s.cols, c, o.Method == Ruiz)
		if err := norms(); err != nil {
			return nil, err
		}
		s.stats.Iterations++
		dev := 0.
		for _, v := range r {
			if v != 0 {
				dev = max(dev, math.Abs(v-1))
			}
		}
		for _, v := range c {
			if v != 0 {
				dev = max(dev, math.Abs(v-1))
			}
		}
		s.stats.MaxDeviation = dev
		s.stats.Converged = dev <= o.Tolerance
		if s.stats.Converged {
			break
		}
	}
	return s, nil
}

// ApplyDense returns a scaled copy of a row-major matrix.
func ApplyDense[T direct.Scalar](s *Scaling, a []T) ([]T, error) {
	if s == nil {
		return nil, direct.ErrDimension
	}
	m, n := len(s.rows), len(s.cols)
	if m > 0 && n > math.MaxInt/m || len(a) != m*n {
		return nil, direct.ErrDimension
	}
	out := make([]T, len(a))
	for i, r := range s.rows {
		for j, c := range s.cols {
			k := i*n + j
			out[k] = scaled(a[k], r, c)
			if !allFinite(out[k]) {
				return nil, direct.ErrNonFinite
			}
		}
	}
	return out, nil
}

// ApplySparse returns scaled numerical CSC values, preserving the pattern.
func ApplySparse[T direct.Scalar](s *Scaling, p *csc.Pattern, v []T) ([]T, error) {
	if s == nil || p == nil || len(s.rows) != p.Rows() || len(s.cols) != p.Cols() || len(v) != p.NNZ() {
		return nil, direct.ErrDimension
	}
	out := make([]T, len(v))
	cp, ri := p.ColumnPointers(), p.RowIndices()
	for j, c := range s.cols {
		for k := cp[j]; k < cp[j+1]; k++ {
			out[k] = scaled(v[k], s.rows[ri[k]], c)
			if !allFinite(out[k]) {
				return nil, direct.ErrNonFinite
			}
		}
	}
	return out, nil
}
func applyVector[T direct.Scalar](x []T, f []float64) ([]T, error) {
	if len(x) != len(f) {
		return nil, direct.ErrDimension
	}
	out := make([]T, len(x))
	for i, v := range x {
		out[i] = scaled(v, f[i], 1)
		if !allFinite(out[i]) {
			return nil, direct.ErrNonFinite
		}
	}
	return out, nil
}

// RHS transforms the original right-hand side to the scaled system.
func RHS[T direct.Scalar](s *Scaling, b []T, mode direct.Transpose) ([]T, error) {
	if s == nil || mode > direct.ConjugateTransposed {
		return nil, direct.ErrDimension
	}
	if mode == direct.NoTranspose {
		return applyVector(b, s.rows)
	}
	return applyVector(b, s.cols)
}

// Solution recovers the original coordinates from a scaled system solution.
func Solution[T direct.Scalar](s *Scaling, x []T, mode direct.Transpose) ([]T, error) {
	if s == nil || mode > direct.ConjugateTransposed {
		return nil, direct.ErrDimension
	}
	if mode == direct.NoTranspose {
		return applyVector(x, s.cols)
	}
	return applyVector(x, s.rows)
}

// Factor wraps a factor of the scaled matrix, exposing solves in original
// coordinates. This also allows original-system refinement and diagnostics.
type Factor[T direct.Scalar] struct {
	s *Scaling
	f direct.Factor[T]
}

func WrapFactor[T direct.Scalar](s *Scaling, f direct.Factor[T]) (*Factor[T], error) {
	if s == nil || f == nil || f.Dimension() != len(s.rows) || f.Dimension() != len(s.cols) {
		return nil, direct.ErrDimension
	}
	return &Factor[T]{s, f}, nil
}
func (f *Factor[T]) Dimension() int { return f.f.Dimension() }
func (f *Factor[T]) Solve(ctx context.Context, b []T) ([]T, error) {
	return f.solve(ctx, b, direct.NoTranspose)
}
func (f *Factor[T]) SolveTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solve(ctx, b, direct.Transposed)
}
func (f *Factor[T]) SolveConjTranspose(ctx context.Context, b []T) ([]T, error) {
	return f.solve(ctx, b, direct.ConjugateTransposed)
}
func (f *Factor[T]) solve(ctx context.Context, b []T, mode direct.Transpose) ([]T, error) {
	if ctx == nil {
		return nil, direct.ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	rhs, err := RHS(f.s, b, mode)
	if err != nil {
		return nil, err
	}
	x, err := direct.Solve(ctx, f.f, rhs, mode)
	if err != nil {
		return nil, err
	}
	return Solution(f.s, x, mode)
}
