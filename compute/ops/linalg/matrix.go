package linalg

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func matrixOutput[T vector.Number](ctx context.Context, e *compute.Execution, dst view.Matrix[T], src ...view.Matrix[T]) error {
	if err := validate(ctx, e, dst); err != nil {
		return err
	}
	if dst.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	for _, a := range src {
		if err := validate(ctx, e, a); err != nil {
			return err
		}
		if dst.Rows() != a.Rows() || dst.Cols() != a.Cols() {
			return vector.ErrLengthMismatch
		}
		if dst.Alias(a) == view.MayOverlap {
			return vector.ErrAliasing
		}
	}
	return nil
}
func rows[T vector.Number](dst view.Matrix[T], src *view.Matrix[T], fn func(view.Vector[T], view.Vector[T]) error) error {
	// Try one contiguous operation before falling back to arbitrary rows.
	if dst.IsContiguous() && (src == nil || src.IsContiguous()) {
		dense, err := dst.Dense().Reshape([]int{dst.NumElements()})
		if err != nil {
			return err
		}
		y, err := dense.AsVector()
		if err != nil {
			return err
		}
		var x view.Vector[T]
		if src != nil {
			d, err := src.Dense().Reshape([]int{src.NumElements()})
			if err != nil {
				return err
			}
			x, err = d.AsVector()
			if err != nil {
				return err
			}
		}
		return fn(y, x)
	}
	for i := 0; i < dst.Rows(); i++ {
		y, err := dst.Row(i)
		if err != nil {
			return err
		}
		var x view.Vector[T]
		if src != nil {
			x, err = src.Row(i)
			if err != nil {
				return err
			}
		}
		if err = fn(y, x); err != nil {
			return err
		}
	}
	return nil
}

// Copy copies an arbitrary strided matrix. It rejects partial overlap.
func (o Operations[T]) Copy(ctx context.Context, e *compute.Execution, dst, src view.Matrix[T]) error {
	if err := matrixOutput(ctx, e, dst, src); err != nil {
		return err
	}
	return rows(dst, &src, func(y, x view.Vector[T]) error { return vector.For[T]().Copy(ctx, e, y, x) })
}
func (o Operations[T]) CopyAsync(ctx context.Context, s *compute.Stream, dst, src view.Matrix[T]) error {
	if err := matrixOutput(ctx, s.Execution(), dst, src); err != nil {
		return err
	}
	return rows(dst, &src, func(y, x view.Vector[T]) error { return vector.For[T]().CopyAsync(ctx, s, y, x) })
}
func (o Operations[T]) TransposeCopy(ctx context.Context, e *compute.Execution, dst, src view.Matrix[T]) error {
	return o.Copy(ctx, e, dst, src.Transpose())
}
func (o Operations[T]) TransposeCopyAsync(ctx context.Context, s *compute.Stream, dst, src view.Matrix[T]) error {
	return o.CopyAsync(ctx, s, dst, src.Transpose())
}
func (o Operations[T]) Scale(ctx context.Context, e *compute.Execution, dst view.Matrix[T], a T) error {
	if err := matrixOutput(ctx, e, dst); err != nil {
		return err
	}
	return rows(dst, nil, func(y, _ view.Vector[T]) error { return vector.For[T]().Scale(ctx, e, y, a) })
}
func (o Operations[T]) ScaleAsync(ctx context.Context, s *compute.Stream, dst view.Matrix[T], a T) error {
	if err := matrixOutput(ctx, s.Execution(), dst); err != nil {
		return err
	}
	return rows(dst, nil, func(y, _ view.Vector[T]) error { return vector.For[T]().ScaleAsync(ctx, s, y, a) })
}
func (o Operations[T]) Fill(ctx context.Context, e *compute.Execution, dst view.Matrix[T], a T) error {
	if err := matrixOutput(ctx, e, dst); err != nil {
		return err
	}
	return rows(dst, nil, func(y, _ view.Vector[T]) error { return vector.For[T]().Fill(ctx, e, y, a) })
}
func (o Operations[T]) FillAsync(ctx context.Context, s *compute.Stream, dst view.Matrix[T], a T) error {
	if err := matrixOutput(ctx, s.Execution(), dst); err != nil {
		return err
	}
	return rows(dst, nil, func(y, _ view.Vector[T]) error { return vector.For[T]().FillAsync(ctx, s, y, a) })
}

// GEMMBatchItem and GEMVBatchItem describe heterogeneous ordered batches.
// The reference implementation reuses selected GEMM/GEMV kernels. It does
// not promise a single launch or parallel execution of independent items.
type GEMMBatchItem[T vector.Number] struct {
	C, A, B     view.Matrix[T]
	Alpha, Beta T
}
type GEMVBatchItem[T vector.Number] struct {
	Y           view.Vector[T]
	A           view.Matrix[T]
	X           view.Vector[T]
	Alpha, Beta T
}

func (o Operations[T]) GEMMBatch(ctx context.Context, e *compute.Execution, batch []GEMMBatchItem[T]) error {
	if err := validate(ctx, e); err != nil {
		return err
	}
	for _, v := range batch {
		if err := gemmValidate(ctx, e, v.C, v.A, v.B); err != nil {
			return err
		}
	}
	for _, v := range batch {
		if err := o.GEMM(ctx, e, v.C, v.A, v.B, v.Alpha, v.Beta); err != nil {
			return err
		}
	}
	return nil
}
func (o Operations[T]) GEMMBatchAsync(ctx context.Context, s *compute.Stream, batch []GEMMBatchItem[T]) error {
	e := s.Execution()
	if err := validate(ctx, e); err != nil {
		return err
	}
	for _, v := range batch {
		if err := gemmValidate(ctx, e, v.C, v.A, v.B); err != nil {
			return err
		}
	}
	for _, v := range batch {
		if err := o.GEMMAsync(ctx, s, v.C, v.A, v.B, v.Alpha, v.Beta); err != nil {
			return err
		}
	}
	return nil
}
func (o Operations[T]) GEMVBatch(ctx context.Context, e *compute.Execution, batch []GEMVBatchItem[T]) error {
	if err := validate(ctx, e); err != nil {
		return err
	}
	for _, v := range batch {
		if err := gemvValidate(ctx, e, v.Y, v.A, v.X); err != nil {
			return err
		}
	}
	for _, v := range batch {
		if err := o.GEMV(ctx, e, v.Y, v.A, v.X, v.Alpha, v.Beta); err != nil {
			return err
		}
	}
	return nil
}
func (o Operations[T]) GEMVBatchAsync(ctx context.Context, s *compute.Stream, batch []GEMVBatchItem[T]) error {
	e := s.Execution()
	if err := validate(ctx, e); err != nil {
		return err
	}
	for _, v := range batch {
		if err := gemvValidate(ctx, e, v.Y, v.A, v.X); err != nil {
			return err
		}
	}
	for _, v := range batch {
		if err := o.GEMVAsync(ctx, s, v.Y, v.A, v.X, v.Alpha, v.Beta); err != nil {
			return err
		}
	}
	return nil
}
