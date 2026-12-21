package preconditioner

import (
	"context"
	"fmt"
	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/operator"
	"go-toolkit/ds/matrix/sparse/csr"
	"slices"
)

// Diagonal implements Jacobi, M=diag(A).
type Diagonal[T Scalar] struct{ d []T }

func JacobiDiagonal[T Scalar](ctx context.Context, d []T, o Options) (*Diagonal[T], error) {
	if ctx == nil || len(d) == 0 {
		return nil, ErrDimension
	}
	if err := validateOptions(o); err != nil {
		return nil, err
	}
	p := &Diagonal[T]{slices.Clone(d)}
	for i := range p.d {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		p.d[i] += num.FromReal[T](o.DiagonalShift)
		if err := pivot(p.d[i], i, o); err != nil {
			return nil, err
		}
	}
	return p, nil
}
func Jacobi[T Scalar](ctx context.Context, m *csr.Matrix[T], o Options) (*Diagonal[T], error) {
	if ctx == nil || m == nil || m.Rows() < 1 || m.Rows() != m.Cols() {
		return nil, ErrDimension
	}
	d := make([]T, m.Rows())
	for i := range d {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		k, ok := m.Slot(i, i)
		if !ok {
			return nil, fmt.Errorf("%w: missing diagonal at row %d", ErrZeroPivot, i)
		}
		d[i] = m.Value(k)
	}
	return JacobiDiagonal(ctx, d, o)
}
func (f *Diagonal[T]) Dimension() int {
	if f == nil {
		return 0
	}
	return len(f.d)
}
func (f *Diagonal[T]) Apply(ctx context.Context, dst, src []T) error {
	if err := operator.Validate(ctx, f.Dimension(), dst, src); err != nil {
		return err
	}
	for i, v := range src {
		if i%1024 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		dst[i] = v / f.d[i]
	}
	return operator.Check(ctx, dst)
}

// BlockDiagonal owns exact LU factors of contiguous diagonal blocks.
type BlockDiagonal[T Scalar] struct {
	n, size int
	factors []*direct.DenseLU[T]
}

// BlockJacobi factors independent contiguous diagonal blocks of the CSR
// matrix, with a possibly smaller final block. It uses no global dense matrix.
func BlockJacobi[T Scalar](ctx context.Context, m *csr.Matrix[T], blockSize int, o Options) (*BlockDiagonal[T], error) {
	if ctx == nil || m == nil || m.Rows() < 1 || m.Rows() != m.Cols() || blockSize < 1 {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateOptions(o); err != nil {
		return nil, err
	}
	if o.MaxBlockElements == 0 {
		o.MaxBlockElements = 10_000_000
	}
	n := m.Rows()
	blockSize = min(blockSize, n)
	// Bound the aggregate dense factors before building any block.
	full, tail := n/blockSize, n%blockSize
	if full > 0 && blockSize > o.MaxBlockElements/blockSize/full {
		return nil, ErrStorageLimit
	}
	remaining := o.MaxBlockElements - full*blockSize*blockSize
	if tail > 0 && tail > remaining/tail {
		return nil, ErrStorageLimit
	}
	p := &BlockDiagonal[T]{n: n, size: blockSize}
	for start := 0; start < n; {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		size := min(blockSize, n-start)
		end := start + size
		a := make([]T, size*size)
		for i := start; i < end; i++ {
			begin, stop := m.RowRange(i)
			for k := begin; k < stop; k++ {
				j := m.Column(k)
				if j >= start && j < end {
					a[(i-start)*size+j-start] = m.Value(k)
				}
			}
			a[(i-start)*size+i-start] += num.FromReal[T](o.DiagonalShift)
		}
		f, err := direct.FactorDense(ctx, size, a)
		if err != nil {
			return nil, fmt.Errorf("block %d: %w", start, err)
		}
		if o.PivotTolerance > 0 {
			packed := f.Packed()
			for i := 0; i < size; i++ {
				if err := pivot(packed[i*size+i], start+i, o); err != nil {
					return nil, err
				}
			}
		}
		p.factors = append(p.factors, f)
		start = end
	}
	return p, nil
}
func (f *BlockDiagonal[T]) Dimension() int {
	if f == nil {
		return 0
	}
	return f.n
}
func (f *BlockDiagonal[T]) Apply(ctx context.Context, dst, src []T) error {
	if err := operator.Validate(ctx, f.Dimension(), dst, src); err != nil {
		return err
	}
	start := 0
	for _, block := range f.factors {
		end := start + block.Dimension()
		x, err := block.Solve(ctx, src[start:end])
		if err != nil {
			return err
		}
		copy(dst[start:end], x)
		start = end
	}
	return operator.Check(ctx, dst)
}
