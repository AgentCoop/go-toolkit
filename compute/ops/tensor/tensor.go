// Package tensor provides typed contiguous array transforms and fused row kernels.
// Shape planning is separate from execution. No backend or host numerical
// fallback is selected implicitly.
package tensor

import (
	"context"
	"errors"
	"math"

	"go-toolkit/compute"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/view"
)

type Real interface{ float32 | float64 }

var ErrShape = errors.New("compute/ops/tensor: invalid shape or option")

// RowKind identifies the mathematical row operation. LogSoftmax and
// normalization preserve shape; Max returns one value per row.
type RowKind uint8

const (
	LogSoftmax RowKind = iota
	LayerNorm
	RMSNorm
	Max
)

type MapKernel[T Real] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[int32]) error
type AdjointKernel[T Real] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[int32], view.Vector[int32]) error
type RowKernel[T Real] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], int, RowKind, T) error
type RowBackKernel[T Real] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[T], int, RowKind, T) error
type MaskKernel[T Real] func(context.Context, compute.KernelContext, view.Vector[T], T, uint64) error

type Operations[T Real] struct {
	MapOp         execop.Pair[MapKernel[T]]
	AdjointOp     execop.Pair[AdjointKernel[T]]
	RowsOp        execop.Pair[RowKernel[T]]
	RowsBackOp    execop.Pair[RowBackKernel[T]]
	DropoutMaskOp execop.Pair[MaskKernel[T]]
}

func define[T Real](suffix string) Operations[T] {
	return Operations[T]{
		execop.DefinePair[MapKernel[T]]("tensor.map", suffix),
		execop.DefinePair[AdjointKernel[T]]("tensor.map_adjoint", suffix),
		execop.DefinePair[RowKernel[T]]("tensor.rows", suffix),
		execop.DefinePair[RowBackKernel[T]]("tensor.rows_backward", suffix),
		execop.DefinePair[MaskKernel[T]]("tensor.dropout_mask", suffix),
	}
}

var f32 = define[float32]("f32")
var f64 = define[float64]("f64")

func Float32() Operations[float32] { return f32 }
func Float64() Operations[float64] { return f64 }

func dense[T view.Scalar](v view.Vector[T]) bool { return v.Valid() && v.Len() > 0 && v.IsContiguous() }
func disjoint[T Real, S view.Scalar](d view.Vector[T], x view.Vector[S]) bool {
	return !view.Overlaps(d.Dense(), x.Dense())
}

// MapAsync fills d[i]=x[indices[i]]. Every out-of-range index (including -1)
// is defined to produce zero. This total operation supports padding, layout
// materialization and repeated reads, without a device status readback.
func (o Operations[T]) MapAsync(ctx context.Context, s *compute.Stream, d, x view.Vector[T], indices view.Vector[int32]) error {
	if s == nil {
		return compute.ErrInvalidExecution
	}
	return o.mapValues(ctx, s.Execution(), s, d, x, indices)
}

// Map is the synchronous form of MapAsync.
func (o Operations[T]) Map(ctx context.Context, e *compute.Execution, d, x view.Vector[T], indices view.Vector[int32]) error {
	return o.mapValues(ctx, e, nil, d, x, indices)
}
func (o Operations[T]) mapValues(ctx context.Context, e *compute.Execution, s *compute.Stream, d, x view.Vector[T], indices view.Vector[int32]) error {
	if !dense(d) || !dense(x) || !dense(indices) || d.Len() != indices.Len() || !disjoint(d, x) || !disjoint(d, indices) {
		return ErrShape
	}
	return execop.Invoke(ctx, e, s, o.MapOp, func(c context.Context, k compute.KernelContext, f MapKernel[T]) error { return f(c, k, d, x, indices) }, d, x, indices)
}

// MapAdjointAsync adds to each d[i] the ordered sum of x[indices[j]] for
// offsets[i] <= j < offsets[i+1]. Offsets are clamped to [0,len(indices)],
// reversed ranges are empty, and out-of-range indices contribute zero.
// A valid reverse CSR plan gives a deterministic transpose of MapAsync.
func (o Operations[T]) MapAdjointAsync(ctx context.Context, s *compute.Stream, d, x view.Vector[T], offsets, indices view.Vector[int32]) error {
	if s == nil {
		return compute.ErrInvalidExecution
	}
	return o.mapAdjoint(ctx, s.Execution(), s, d, x, offsets, indices)
}

// MapAdjoint is the synchronous form of MapAdjointAsync.
func (o Operations[T]) MapAdjoint(ctx context.Context, e *compute.Execution, d, x view.Vector[T], offsets, indices view.Vector[int32]) error {
	return o.mapAdjoint(ctx, e, nil, d, x, offsets, indices)
}
func (o Operations[T]) mapAdjoint(ctx context.Context, e *compute.Execution, s *compute.Stream, d, x view.Vector[T], offsets, indices view.Vector[int32]) error {
	if !dense(d) || !dense(x) || !dense(offsets) || !dense(indices) || offsets.Len()-1 != d.Len() || !disjoint(d, x) || !disjoint(d, offsets) || !disjoint(d, indices) {
		return ErrShape
	}
	return execop.Invoke(ctx, e, s, o.AdjointOp, func(c context.Context, k compute.KernelContext, f AdjointKernel[T]) error {
		return f(c, k, d, x, offsets, indices)
	}, d, x, offsets, indices)
}
func rowShape[T Real](d, x view.Vector[T], cols int, kind RowKind, eps T) bool {
	if !dense(d) || !dense(x) || cols < 1 || x.Len()%cols != 0 || kind > Max {
		return false
	}
	if (kind == LayerNorm || kind == RMSNorm) && (!(eps > 0) || math.IsInf(float64(eps), 0)) {
		return false
	}
	if kind == Max {
		return d.Len() == x.Len()/cols
	}
	return d.Len() == x.Len()
}

// RowsAsync computes independent contiguous row operations.
// Normalization uses population variance (or mean square for RMSNorm).
func (o Operations[T]) RowsAsync(ctx context.Context, s *compute.Stream, d, x view.Vector[T], cols int, kind RowKind, epsilon T) error {
	if s == nil {
		return compute.ErrInvalidExecution
	}
	return o.rows(ctx, s.Execution(), s, d, x, cols, kind, epsilon)
}

// Rows is the synchronous form of RowsAsync.
func (o Operations[T]) Rows(ctx context.Context, e *compute.Execution, d, x view.Vector[T], cols int, kind RowKind, epsilon T) error {
	return o.rows(ctx, e, nil, d, x, cols, kind, epsilon)
}
func (o Operations[T]) rows(ctx context.Context, e *compute.Execution, s *compute.Stream, d, x view.Vector[T], cols int, kind RowKind, epsilon T) error {
	if !rowShape(d, x, cols, kind, epsilon) || !disjoint(d, x) {
		return ErrShape
	}
	return execop.Invoke(ctx, e, s, o.RowsOp, func(c context.Context, k compute.KernelContext, f RowKernel[T]) error {
		return f(c, k, d, x, cols, kind, epsilon)
	}, d, x)
}

// RowsBackwardAsync writes the vector-Jacobian product. For LogSoftmax,
// x must be the saved log-probabilities; for other operations x is the primal.
// Max ties select the first index. d must not overlap any source.
func (o Operations[T]) RowsBackwardAsync(ctx context.Context, s *compute.Stream, d, x, g view.Vector[T], cols int, kind RowKind, epsilon T) error {
	if s == nil {
		return compute.ErrInvalidExecution
	}
	return o.rowsBackward(ctx, s.Execution(), s, d, x, g, cols, kind, epsilon)
}

// RowsBackward is the synchronous form of RowsBackwardAsync.
func (o Operations[T]) RowsBackward(ctx context.Context, e *compute.Execution, d, x, g view.Vector[T], cols int, kind RowKind, epsilon T) error {
	return o.rowsBackward(ctx, e, nil, d, x, g, cols, kind, epsilon)
}
func (o Operations[T]) rowsBackward(ctx context.Context, e *compute.Execution, s *compute.Stream, d, x, g view.Vector[T], cols int, kind RowKind, epsilon T) error {
	if !rowShape(g, x, cols, kind, epsilon) || !dense(d) || d.Len() != x.Len() || !disjoint(d, x) || !disjoint(d, g) {
		return ErrShape
	}
	return execop.Invoke(ctx, e, s, o.RowsBackOp, func(c context.Context, k compute.KernelContext, f RowBackKernel[T]) error {
		return f(c, k, d, x, g, cols, kind, epsilon)
	}, d, x, g)
}

// DropoutMaskAsync produces an inverted Bernoulli mask with explicit seed.
// The probability is in [0,1); the result is 0 or 1/(1-p).
func (o Operations[T]) DropoutMaskAsync(ctx context.Context, s *compute.Stream, d view.Vector[T], p T, seed uint64) error {
	if s == nil {
		return compute.ErrInvalidExecution
	}
	return o.dropoutMask(ctx, s.Execution(), s, d, p, seed)
}

// DropoutMask is the synchronous form of DropoutMaskAsync.
func (o Operations[T]) DropoutMask(ctx context.Context, e *compute.Execution, d view.Vector[T], p T, seed uint64) error {
	return o.dropoutMask(ctx, e, nil, d, p, seed)
}
func (o Operations[T]) dropoutMask(ctx context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[T], p T, seed uint64) error {
	if !dense(d) || !(p >= 0 && p < 1) || math.IsInf(1/(1-float64(p)), 0) {
		return ErrShape
	}
	return execop.Invoke(ctx, e, s, o.DropoutMaskOp, func(c context.Context, k compute.KernelContext, f MaskKernel[T]) error { return f(c, k, d, p, seed) }, d)
}
