// Package sorting exposes stable sort and argsort with explicit resident
// scratch storage. NaNs sort last in either direction; ties preserve input order.
package sorting

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type Ordered interface {
	float32 | float64 | int32 | int64 | uint32 | uint64
}
type Order uint8

const (
	Ascending Order = iota
	Descending
)

var ErrOrder = errors.New("compute/sorting: invalid order")

type SortKernel[T Ordered] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[T], Order) error
type ArgsortKernel[T Ordered] func(context.Context, compute.KernelContext, view.Vector[int64], view.Vector[T], view.Vector[int64], Order) error
type Operations[T Ordered] struct {
	SortOp    execop.Pair[SortKernel[T]]
	ArgsortOp execop.Pair[ArgsortKernel[T]]
}

func define[T Ordered](s string) Operations[T] {
	return Operations[T]{execop.DefinePair[SortKernel[T]]("sorting.sort", s), execop.DefinePair[ArgsortKernel[T]]("sorting.argsort", s)}
}

var f32 = define[float32]("f32")

func Float32() Operations[float32] { return f32 }

var f64 = define[float64]("f64")

func Float64() Operations[float64] { return f64 }

var i32 = define[int32]("i32")

func Int32() Operations[int32] { return i32 }

var i64 = define[int64]("i64")

func Int64() Operations[int64] { return i64 }

var u32 = define[uint32]("u32")

func Uint32() Operations[uint32] { return u32 }

var u64 = define[uint64]("u64")

func Uint64() Operations[uint64] { return u64 }
func (o Operations[T]) sort(c context.Context, e *compute.Execution, s *compute.Stream, d, x, tmp view.Vector[T], order Order) error {
	if order > Descending {
		return ErrOrder
	}
	if d.Len() != x.Len() || tmp.Len() != x.Len() {
		return vector.ErrLengthMismatch
	}
	if d.MaySelfOverlap() || tmp.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if d.Alias(x) == view.MayOverlap || tmp.Region().Overlaps(d.Region()) || tmp.Region().Overlaps(x.Region()) {
		return vector.ErrAliasing
	}
	return execop.Invoke(c, e, s, o.SortOp, func(c context.Context, k compute.KernelContext, f SortKernel[T]) error {
		return f(c, k, d, x, tmp, order)
	}, x, d, tmp)
}
func (o Operations[T]) argsort(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[int64], x view.Vector[T], tmp view.Vector[int64], order Order) error {
	if order > Descending {
		return ErrOrder
	}
	if d.Len() != x.Len() || tmp.Len() != x.Len() {
		return vector.ErrLengthMismatch
	}
	if d.MaySelfOverlap() || tmp.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if d.Region().Overlaps(x.Region()) || tmp.Region().Overlaps(d.Region()) || tmp.Region().Overlaps(x.Region()) {
		return vector.ErrAliasing
	}
	return execop.Invoke(c, e, s, o.ArgsortOp, func(c context.Context, k compute.KernelContext, f ArgsortKernel[T]) error {
		return f(c, k, d, x, tmp, order)
	}, x, d, tmp)
}

// Sort writes stable sorted values; scratch has the same length and dtype.
func (o Operations[T]) Sort(c context.Context, e *compute.Execution, d, x, tmp view.Vector[T], order Order) error {
	return o.sort(c, e, nil, d, x, tmp, order)
}
func (o Operations[T]) SortAsync(c context.Context, s *compute.Stream, d, x, tmp view.Vector[T], order Order) error {
	return o.sort(c, s.Execution(), s, d, x, tmp, order)
}

// Argsort writes the stable permutation of zero-based logical input indices.
func (o Operations[T]) Argsort(c context.Context, e *compute.Execution, d view.Vector[int64], x view.Vector[T], tmp view.Vector[int64], order Order) error {
	return o.argsort(c, e, nil, d, x, tmp, order)
}
func (o Operations[T]) ArgsortAsync(c context.Context, s *compute.Stream, d view.Vector[int64], x view.Vector[T], tmp view.Vector[int64], order Order) error {
	return o.argsort(c, s.Execution(), s, d, x, tmp, order)
}
