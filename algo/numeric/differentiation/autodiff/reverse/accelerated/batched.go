package accelerated

import (
	"context"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/ops/linalg"
)

type batchShape struct{ b, m, k, n int }

// MatMulND performs matrix multiplication over the trailing two dimensions,
// broadcasting the leading batch axes. Operands must have rank at least two.
// Each independent matrix multiplication uses the selected backend's GEMM.
func (t *TapeOf[T]) MatMulND(ctx context.Context, a, b Array) (Array, error) {
	if err := t.Validate(ctx, a.value); err != nil {
		return Array{}, err
	}
	if err := t.Validate(ctx, b.value); err != nil {
		return Array{}, err
	}
	ar, br := len(a.dims), len(b.dims)
	if ar < 2 || br < 2 {
		return Array{}, autodiff.ErrDimension
	}
	m, k, n := a.dims[ar-2], a.dims[ar-1], b.dims[br-1]
	if b.dims[br-2] != k {
		return Array{}, autodiff.ErrDimension
	}
	rank := max(ar, br) - 2
	batch := make(descriptor.Shape, rank)
	for i := range batch {
		u, v := 1, 1
		if j := i - rank + ar - 2; j >= 0 {
			u = a.dims[j]
		}
		if j := i - rank + br - 2; j >= 0 {
			v = b.dims[j]
		}
		if u != v && u != 1 && v != 1 {
			return Array{}, autodiff.ErrDimension
		}
		batch[i] = max(u, v)
	}
	adims := append(batch.Clone(), m, k)
	bdims := append(batch.Clone(), k, n)
	out := append(batch.Clone(), m, n)
	if _, err := count(out); err != nil {
		return Array{}, err
	}
	aa, err := t.BroadcastND(ctx, a, adims...)
	if err != nil {
		return Array{}, err
	}
	bb, err := t.BroadcastND(ctx, b, bdims...)
	if err != nil {
		return Array{}, err
	}
	batches, err := count(batch)
	if err != nil {
		return Array{}, err
	}
	x, err := t.get(aa.value)
	if err != nil {
		return Array{}, err
	}
	y, err := t.get(bb.value)
	if err != nil {
		return Array{}, err
	}
	r, err := t.allocate(ctx, batches*m, n, x.active || y.active, batchMatMul)
	if err != nil {
		return Array{}, err
	}
	r.batch = batchShape{batches, m, k, n}
	for i := 0; i < batches; i++ {
		av, _ := x.value.Slice(i*m*k, (i+1)*m*k)
		bv, _ := y.value.Slice(i*k*n, (i+1)*k*n)
		dv, _ := r.value.Slice(i*m*n, (i+1)*m*n)
		if err = t.lo.GEMMAsync(ctx, t.stream, matrix(dv, m, n), matrix(av, m, k), matrix(bv, k, n), 1, 0); err != nil {
			return Array{}, t.fail(err)
		}
	}
	z, err := t.makeRecord(ctx, r, aa.value, bb.value)
	if err != nil {
		return Array{}, err
	}
	return Array{z, out}, nil
}
func (t *TapeOf[T]) batchBack(ctx context.Context, r, a, b *record[T]) error {
	q := r.batch
	m, k, n := q.m, q.k, q.n
	for i := 0; i < q.b; i++ {
		gv, _ := r.grad.Slice(i*m*n, (i+1)*m*n)
		if a.active {
			d, _ := a.grad.Slice(i*m*k, (i+1)*m*k)
			v, _ := b.value.Slice(i*k*n, (i+1)*k*n)
			if err := t.lo.GEMMExAsync(ctx, t.stream, matrix(d, m, k), matrix(gv, m, n), matrix(v, k, n), 1, 1, linalg.GEMMOptions{TransB: linalg.Trans}); err != nil {
				return err
			}
		}
		if b.active {
			d, _ := b.grad.Slice(i*k*n, (i+1)*k*n)
			v, _ := a.value.Slice(i*m*k, (i+1)*m*k)
			if err := t.lo.GEMMExAsync(ctx, t.stream, matrix(d, k, n), matrix(v, m, k), matrix(gv, m, n), 1, 1, linalg.GEMMOptions{TransA: linalg.Trans}); err != nil {
				return err
			}
		}
	}
	return nil
}
