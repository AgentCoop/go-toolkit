package preconditioner

import (
	"context"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/operator"
	"go-toolkit/ds/matrix/sparse/csr"
)

// IncompleteLU owns a unit-lower and upper ILU(0) factor in the original
// CSR pattern, without pivoting or new structural entries.
type IncompleteLU[T Scalar] struct{ d factorData[T] }

func ILU0[T Scalar](ctx context.Context, m *csr.Matrix[T], o Options) (*IncompleteLU[T], error) {
	d, err := copyData(ctx, m, o)
	if err != nil {
		return nil, err
	}
	for i := 0; i < d.n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := d.rp[i+1]
		for k := d.rp[i]; k < d.diag[i]; k++ {
			j := d.ci[k]
			l := d.v[k] / d.v[d.diag[j]]
			if !num.Finite(l) {
				return nil, ErrNonFinite
			}
			d.v[k] = l
			// Intersect the remainder of row i with the upper part of row j.
			// Missing structural entries are dropped (zero fill).
			q, t := k+1, d.diag[j]+1
			for q < end && t < d.rp[j+1] {
				a, b := d.ci[q], d.ci[t]
				switch {
				case a < b:
					q++
				case a > b:
					t++
				default:
					d.v[q] -= l * d.v[t]
					if !num.Finite(d.v[q]) {
						return nil, ErrNonFinite
					}
					q++
					t++
				}
			}
		}
		if err := pivot(d.v[d.diag[i]], i, o); err != nil {
			return nil, err
		}
	}
	return &IncompleteLU[T]{d}, nil
}
func (f *IncompleteLU[T]) Dimension() int {
	if f == nil {
		return 0
	}
	return f.d.n
}
func (f *IncompleteLU[T]) NNZ() int { return len(f.d.v) }
func (f *IncompleteLU[T]) Apply(ctx context.Context, dst, src []T) error {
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
		dst[i] = v
	}
	for i := d.n - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return err
		}
		v := dst[i]
		for k := d.diag[i] + 1; k < d.rp[i+1]; k++ {
			v -= d.v[k] * dst[d.ci[k]]
		}
		dst[i] = v / d.v[d.diag[i]]
	}
	return operator.Check(ctx, dst)
}
