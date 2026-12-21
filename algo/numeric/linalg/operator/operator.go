// Package operator defines matrix-free host linear operators for Krylov
// algorithms. Matrix storage and numerical factorization remain separate.
package operator

import (
	"context"
	"errors"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/ds/matrix/sparse/csc"
	"go-toolkit/ds/matrix/sparse/csr"
	"math"
	"slices"
)

type Scalar interface{ float64 | complex128 }

var (
	ErrDimension = errors.New("operator: invalid dimension")
	ErrNonFinite = errors.New("operator: nonfinite input or result")
)

// Operator represents a square linear mapping. Apply overwrites dst with
// A*src. Source and destination must not overlap. Implementations must not
// mutate or retain src or dst, and must observe context cancellation.
// A preconditioner uses the same contract to compute M^-1*src instead.
type Operator[T Scalar] interface {
	Dimension() int
	Apply(ctx context.Context, dst, src []T) error
}

// ApplyFunc enables stencil, matrix-free and external backend adapters.
type ApplyFunc[T Scalar] func(context.Context, []T, []T) error
type Func[T Scalar] struct {
	n     int
	apply ApplyFunc[T]
}

func NewFunc[T Scalar](n int, fn ApplyFunc[T]) (*Func[T], error) {
	if n < 1 || fn == nil {
		return nil, ErrDimension
	}
	return &Func[T]{n, fn}, nil
}
func (f *Func[T]) Dimension() int {
	if f == nil {
		return 0
	}
	return f.n
}
func (f *Func[T]) Apply(ctx context.Context, dst, src []T) error {
	if f == nil || f.apply == nil {
		return ErrDimension
	}
	if err := Validate(ctx, f.n, dst, src); err != nil {
		return err
	}
	if err := f.apply(ctx, dst, src); err != nil {
		return err
	}
	return Check(ctx, dst)
}

// Validate checks square operator arguments without inspecting array overlap.
func Validate[T Scalar](ctx context.Context, n int, dst, src []T) error {
	if ctx == nil || n < 1 || len(dst) != n || len(src) != n {
		return ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !num.AllFinite(src) {
		return ErrNonFinite
	}
	return nil
}
func Check[T Scalar](ctx context.Context, dst []T) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !num.AllFinite(dst) {
		return ErrNonFinite
	}
	return nil
}

// Dense is an immutable row-major square operator.
type Dense[T Scalar] struct {
	n int
	a []T
}

func NewDense[T Scalar](n int, a []T) (*Dense[T], error) {
	if n < 1 || n > math.MaxInt/n || len(a) != n*n {
		return nil, ErrDimension
	}
	if !num.AllFinite(a) {
		return nil, ErrNonFinite
	}
	return &Dense[T]{n, slices.Clone(a)}, nil
}
func (d *Dense[T]) Dimension() int {
	if d == nil {
		return 0
	}
	return d.n
}
func (d *Dense[T]) Apply(ctx context.Context, dst, src []T) error {
	if d == nil {
		return ErrDimension
	}
	if err := Validate(ctx, d.n, dst, src); err != nil {
		return err
	}
	for i := 0; i < d.n; i++ {
		if i%64 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		var sum T
		for j, v := range d.a[i*d.n : (i+1)*d.n] {
			sum += v * src[j]
		}
		dst[i] = sum
	}
	return Check(ctx, dst)
}

// Sparse uses an immutable CSR matrix for row-oriented products.
type Sparse[T Scalar] struct{ m *csr.Matrix[T] }

func NewCSR[T Scalar](m *csr.Matrix[T]) (*Sparse[T], error) {
	if m == nil || m.Rows() < 1 || m.Rows() != m.Cols() {
		return nil, ErrDimension
	}
	for k := 0; k < m.NNZ(); k++ {
		if !num.Finite(m.Value(k)) {
			return nil, ErrNonFinite
		}
	}
	return &Sparse[T]{m}, nil
}

// NewCSC converts once, not on each matrix-vector product.
func NewCSC[T Scalar](p *csc.Pattern, v []T) (*Sparse[T], error) {
	m, err := csr.FromCSC(p, v)
	if err != nil {
		return nil, err
	}
	return NewCSR(m)
}
func (s *Sparse[T]) Dimension() int {
	if s == nil || s.m == nil {
		return 0
	}
	return s.m.Rows()
}
func (s *Sparse[T]) Matrix() *csr.Matrix[T] { return s.m }
func (s *Sparse[T]) Apply(ctx context.Context, dst, src []T) error {
	n := s.Dimension()
	if err := Validate(ctx, n, dst, src); err != nil {
		return err
	}
	for i := 0; i < n; i++ {
		if i%64 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		begin, end := s.m.RowRange(i)
		var sum T
		for k := begin; k < end; k++ {
			sum += s.m.Value(k) * src[s.m.Column(k)]
		}
		dst[i] = sum
	}
	return Check(ctx, dst)
}
