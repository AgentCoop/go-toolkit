package preconditioner

import (
	"context"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/operator"
	"go-toolkit/ds/matrix/sparse/csr"
	"math"
)

// IncompleteCholesky owns the lower IC(0) factor. Only the original lower
// triangle's structure is retained; the upper factor is its adjoint.
type IncompleteCholesky[T Scalar] struct{ d factorData[T] }

// IC0 computes an incomplete Cholesky factor using the supplied lower
// triangle. The caller guarantees Hermitian positive definiteness; no
// fill or numerical pivoting is performed. IC(0) can break down even for
// positive-definite matrices; a caller-selected shift may help.
func IC0[T Scalar](ctx context.Context, m *csr.Matrix[T], o Options) (*IncompleteCholesky[T], error) {
	d, err := copyData(ctx, m, o)
	if err != nil {
		return nil, err
	}
	// Compact the selected triangle in place before factorization.
	write := 0
	for i := 0; i < d.n; i++ {
		begin, end := d.rp[i], d.diag[i]+1
		d.rp[i] = write
		ncopy := end - begin
		copy(d.ci[write:], d.ci[begin:end])
		copy(d.v[write:], d.v[begin:end])
		write += ncopy
		d.diag[i] = write - 1
	}
	d.rp[d.n] = write
	d.ci = d.ci[:write:write]
	d.v = d.v[:write:write]
	for i := 0; i < d.n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for k := d.rp[i]; k < d.diag[i]; k++ {
			j := d.ci[k]
			v := d.v[k]
			// Accumulate the common earlier columns of L(i,:) and L(j,:).
			a, b := d.rp[i], d.rp[j]
			for a < k && b < d.diag[j] {
				switch {
				case d.ci[a] < d.ci[b]:
					a++
				case d.ci[a] > d.ci[b]:
					b++
				default:
					v -= d.v[a] * num.Conj(d.v[b])
					a++
					b++
				}
			}
			d.v[k] = v / d.v[d.diag[j]]
			if !num.Finite(d.v[k]) {
				return nil, ErrNonFinite
			}
		}
		diag, err := positiveDiagonal(d.v[d.diag[i]], i, o)
		if err != nil {
			return nil, err
		}
		for k := d.rp[i]; k < d.diag[i]; k++ {
			a := num.Abs(d.v[k])
			diag -= a * a
		}
		if !num.FiniteReal(diag) {
			return nil, ErrNonFinite
		}
		if diag <= o.PivotTolerance {
			return nil, ErrNotPositiveDefinite
		}
		d.v[d.diag[i]] = num.FromReal[T](math.Sqrt(diag))
	}
	return &IncompleteCholesky[T]{d}, nil
}
func (f *IncompleteCholesky[T]) Dimension() int {
	if f == nil {
		return 0
	}
	return f.d.n
}
func (f *IncompleteCholesky[T]) NNZ() int { return len(f.d.v) }
func (f *IncompleteCholesky[T]) Apply(ctx context.Context, dst, src []T) error {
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
			v -= d.v[k] * dst[d.ci[k]]
		}
		dst[i] = v / d.v[d.diag[i]]
	}
	// L^H solve; scatter contributions from the stored lower rows.
	for i := d.n - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return err
		}
		dst[i] /= num.Conj(d.v[d.diag[i]])
		for k := d.rp[i]; k < d.diag[i]; k++ {
			dst[d.ci[k]] -= num.Conj(d.v[k]) * dst[i]
		}
	}
	return operator.Check(ctx, dst)
}
