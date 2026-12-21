package preconditioner

import (
	"context"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/operator"
	"go-toolkit/ds/matrix/sparse/csr"
)

// SymmetricSOR applies the inverse of
// (D+omega*L) D^-1 (D+omega*U)/(omega*(2-omega)).
// For a Hermitian matrix with positive diagonal this is HPD.
type SymmetricSOR[T Scalar] struct {
	d            factorData[T]
	omega, scale T
}

// SSOR requires 0 < omega < 2 and a real positive diagonal. The caller
// supplies the full matrix (both triangles), and guarantees Hermitian
// structure for use with CG/MINRES.
func SSOR[T Scalar](ctx context.Context, m *csr.Matrix[T], omega float64, o Options) (*SymmetricSOR[T], error) {
	if !num.FiniteReal(omega) || omega <= 0 || omega >= 2 {
		return nil, ErrInvalidOptions
	}
	d, err := copyData(ctx, m, o)
	if err != nil {
		return nil, err
	}
	for i, k := range d.diag {
		v, err := positiveDiagonal(d.v[k], i, o)
		if err != nil {
			return nil, err
		}
		d.v[k] = num.FromReal[T](v)
	}
	return &SymmetricSOR[T]{d, num.FromReal[T](omega), num.FromReal[T](omega * (2 - omega))}, nil
}
func (f *SymmetricSOR[T]) Dimension() int {
	if f == nil {
		return 0
	}
	return f.d.n
}
func (f *SymmetricSOR[T]) Apply(ctx context.Context, dst, src []T) error {
	if err := operator.Validate(ctx, f.Dimension(), dst, src); err != nil {
		return err
	}
	d := f.d
	for i := 0; i < d.n; i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		v := src[i]
		for k := d.rp[i]; k < d.diag[i]; k++ {
			v -= f.omega * d.v[k] * dst[d.ci[k]]
		}
		dst[i] = v / d.v[d.diag[i]]
	}
	for i := d.n - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return err
		}
		v := dst[i] * d.v[d.diag[i]]
		for k := d.diag[i] + 1; k < d.rp[i+1]; k++ {
			v -= f.omega * d.v[k] * dst[d.ci[k]]
		}
		dst[i] = v / d.v[d.diag[i]]
	}
	for i := range dst {
		dst[i] *= f.scale
	}
	return operator.Check(ctx, dst)
}
