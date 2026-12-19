package reduction

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

var ErrEmpty = errors.New("compute/reduction: empty input")
var ErrDegreesOfFreedom = errors.New("compute/reduction: invalid degrees of freedom")
var ErrUnordered = errors.New("compute/reduction: operation requires real input")

type ValueKind uint8

const (
	SumKind ValueKind = iota
	ProductKind
	MeanKind
)

type StatKind uint8

const (
	VarianceKind StatKind = iota
	StdDevKind
	RMSKind
	SumSquaresKind
	LogSumExpKind
)

type CountKind uint8

const (
	CountNonZeroKind CountKind = iota
	AllKind
	AnyKind
)

type ValueKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], ValueKind) error
type StatKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[float64], view.Vector[T], StatKind, int) error
type CountKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[int64], view.Vector[T], CountKind) error
type ExtremaKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[int64], view.Vector[T], bool) error
type Core[T vector.Number] struct {
	AllFiniteOp                               dispatch.Operation[AllFiniteKernel[T]]
	AllFiniteIntoOp, AllFiniteAsyncOp         dispatch.Operation[AllFiniteIntoKernel[T]]
	WeightedErrorOp                           dispatch.Operation[WeightedErrorKernel[T]]
	WeightedErrorIntoOp, WeightedErrorAsyncOp dispatch.Operation[WeightedErrorIntoKernel[T]]
	SumOp, ProductOp, MeanOp                  execop.Pair[ValueKernel[T]]
	StatOp                                    execop.Pair[StatKernel[T]]
	CountOp                                   execop.Pair[CountKernel[T]]
	ExtremaOp                                 execop.Pair[ExtremaKernel[T]]
}

func core[T vector.Number](s string) Core[T] {
	return Core[T]{
		dispatch.Define[AllFiniteKernel[T]]("reduction.all_finite." + s),
		dispatch.Define[AllFiniteIntoKernel[T]]("reduction.all_finite.into." + s), dispatch.Define[AllFiniteIntoKernel[T]]("reduction.all_finite.async." + s),
		dispatch.Define[WeightedErrorKernel[T]]("reduction.weighted_error." + s),
		dispatch.Define[WeightedErrorIntoKernel[T]]("reduction.weighted_error.into." + s), dispatch.Define[WeightedErrorIntoKernel[T]]("reduction.weighted_error.async." + s),
		execop.DefinePair[ValueKernel[T]]("reduction.sum", s), execop.DefinePair[ValueKernel[T]]("reduction.product", s), execop.DefinePair[ValueKernel[T]]("reduction.mean", s),
		execop.DefinePair[StatKernel[T]]("reduction.statistics", s), execop.DefinePair[CountKernel[T]]("reduction.count", s), execop.DefinePair[ExtremaKernel[T]]("reduction.extrema", s),
	}
}
func result[D, X view.Scalar](d view.Vector[D], x view.Vector[X]) error {
	if d.Len() != 1 {
		return vector.ErrLengthMismatch
	}
	if d.Region().Overlaps(x.Region()) {
		return vector.ErrAliasing
	}
	return nil
}
func (o Core[T]) value(c context.Context, e *compute.Execution, s *compute.Stream, d, x view.Vector[T], kind ValueKind, p execop.Pair[ValueKernel[T]]) error {
	if err := result(d, x); err != nil {
		return err
	}
	if kind == MeanKind && x.Len() == 0 {
		return ErrEmpty
	}
	return execop.Invoke(c, e, s, p, func(c context.Context, k compute.KernelContext, f ValueKernel[T]) error { return f(c, k, d, x, kind) }, x, d)
}
func (o Core[T]) stat(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[float64], x view.Vector[T], kind StatKind, ddof int) error {
	if err := result(d, x); err != nil {
		return err
	}
	if kind == VarianceKind || kind == StdDevKind {
		if ddof < 0 || ddof >= x.Len() {
			return ErrDegreesOfFreedom
		}
	}
	if kind == RMSKind && x.Len() == 0 {
		return ErrEmpty
	}
	if kind == LogSumExpKind && !ordered[T]() {
		return ErrUnordered
	}
	return execop.Invoke(c, e, s, o.StatOp, func(c context.Context, k compute.KernelContext, f StatKernel[T]) error {
		return f(c, k, d, x, kind, ddof)
	}, x, d)
}
func (o Core[T]) count(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[int64], x view.Vector[T], kind CountKind) error {
	if err := result(d, x); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.CountOp, func(c context.Context, k compute.KernelContext, f CountKernel[T]) error { return f(c, k, d, x, kind) }, x, d)
}
func ordered[T vector.Number]() bool {
	switch any(*new(T)).(type) {
	case float32, float64:
		return true
	}
	return false
}
func (o Core[T]) extreme(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[T], idx view.Vector[int64], x view.Vector[T], maximum bool) error {
	if !ordered[T]() {
		return ErrUnordered
	}
	if x.Len() == 0 {
		return ErrEmpty
	}
	if err := result(d, x); err != nil {
		return err
	}
	if err := result(idx, x); err != nil {
		return err
	}
	if d.Region().Overlaps(idx.Region()) {
		return vector.ErrAliasing
	}
	return execop.Invoke(c, e, s, o.ExtremaOp, func(c context.Context, k compute.KernelContext, f ExtremaKernel[T]) error {
		return f(c, k, d, idx, x, maximum)
	}, x, d, idx)
}

// Sum writes a resident scalar result.
func (o Core[T]) Sum(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.value(c, e, nil, d, x, SumKind, o.SumOp)
}
func (o Core[T]) SumAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.value(c, s.Execution(), s, d, x, SumKind, o.SumOp)
}

// Product writes a resident scalar result.
func (o Core[T]) Product(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.value(c, e, nil, d, x, ProductKind, o.ProductOp)
}
func (o Core[T]) ProductAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.value(c, s.Execution(), s, d, x, ProductKind, o.ProductOp)
}

// Mean writes a resident scalar result.
func (o Core[T]) Mean(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.value(c, e, nil, d, x, MeanKind, o.MeanOp)
}
func (o Core[T]) MeanAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.value(c, s.Execution(), s, d, x, MeanKind, o.MeanOp)
}

// Variance writes a float64 resident result; ddof selects the denominator n-ddof.
func (o Core[T]) Variance(c context.Context, e *compute.Execution, d view.Vector[float64], x view.Vector[T], ddof int) error {
	return o.stat(c, e, nil, d, x, VarianceKind, ddof)
}
func (o Core[T]) VarianceAsync(c context.Context, s *compute.Stream, d view.Vector[float64], x view.Vector[T], ddof int) error {
	return o.stat(c, s.Execution(), s, d, x, VarianceKind, ddof)
}

// StdDev writes a float64 resident result; ddof selects the denominator n-ddof.
func (o Core[T]) StdDev(c context.Context, e *compute.Execution, d view.Vector[float64], x view.Vector[T], ddof int) error {
	return o.stat(c, e, nil, d, x, StdDevKind, ddof)
}
func (o Core[T]) StdDevAsync(c context.Context, s *compute.Stream, d view.Vector[float64], x view.Vector[T], ddof int) error {
	return o.stat(c, s.Execution(), s, d, x, StdDevKind, ddof)
}

// RMS writes a float64 resident result.
func (o Core[T]) RMS(c context.Context, e *compute.Execution, d view.Vector[float64], x view.Vector[T]) error {
	return o.stat(c, e, nil, d, x, RMSKind, 0)
}
func (o Core[T]) RMSAsync(c context.Context, s *compute.Stream, d view.Vector[float64], x view.Vector[T]) error {
	return o.stat(c, s.Execution(), s, d, x, RMSKind, 0)
}

// SumSquares writes a float64 resident result.
func (o Core[T]) SumSquares(c context.Context, e *compute.Execution, d view.Vector[float64], x view.Vector[T]) error {
	return o.stat(c, e, nil, d, x, SumSquaresKind, 0)
}
func (o Core[T]) SumSquaresAsync(c context.Context, s *compute.Stream, d view.Vector[float64], x view.Vector[T]) error {
	return o.stat(c, s.Execution(), s, d, x, SumSquaresKind, 0)
}

// LogSumExp writes a float64 resident result.
func (o Core[T]) LogSumExp(c context.Context, e *compute.Execution, d view.Vector[float64], x view.Vector[T]) error {
	return o.stat(c, e, nil, d, x, LogSumExpKind, 0)
}
func (o Core[T]) LogSumExpAsync(c context.Context, s *compute.Stream, d view.Vector[float64], x view.Vector[T]) error {
	return o.stat(c, s.Execution(), s, d, x, LogSumExpKind, 0)
}

// CountNonZero writes an int64 count or predicate (0/1).
func (o Core[T]) CountNonZero(c context.Context, e *compute.Execution, d view.Vector[int64], x view.Vector[T]) error {
	return o.count(c, e, nil, d, x, CountNonZeroKind)
}
func (o Core[T]) CountNonZeroAsync(c context.Context, s *compute.Stream, d view.Vector[int64], x view.Vector[T]) error {
	return o.count(c, s.Execution(), s, d, x, CountNonZeroKind)
}

// All writes an int64 count or predicate (0/1).
func (o Core[T]) All(c context.Context, e *compute.Execution, d view.Vector[int64], x view.Vector[T]) error {
	return o.count(c, e, nil, d, x, AllKind)
}
func (o Core[T]) AllAsync(c context.Context, s *compute.Stream, d view.Vector[int64], x view.Vector[T]) error {
	return o.count(c, s.Execution(), s, d, x, AllKind)
}

// Any writes an int64 count or predicate (0/1).
func (o Core[T]) Any(c context.Context, e *compute.Execution, d view.Vector[int64], x view.Vector[T]) error {
	return o.count(c, e, nil, d, x, AnyKind)
}
func (o Core[T]) AnyAsync(c context.Context, s *compute.Stream, d view.Vector[int64], x view.Vector[T]) error {
	return o.count(c, s.Execution(), s, d, x, AnyKind)
}

// Min writes the value and first logical index; NaN propagates.
func (o Core[T]) Min(c context.Context, e *compute.Execution, d view.Vector[T], idx view.Vector[int64], x view.Vector[T]) error {
	return o.extreme(c, e, nil, d, idx, x, false)
}
func (o Core[T]) MinAsync(c context.Context, s *compute.Stream, d view.Vector[T], idx view.Vector[int64], x view.Vector[T]) error {
	return o.extreme(c, s.Execution(), s, d, idx, x, false)
}

// Max writes the value and first logical index; NaN propagates.
func (o Core[T]) Max(c context.Context, e *compute.Execution, d view.Vector[T], idx view.Vector[int64], x view.Vector[T]) error {
	return o.extreme(c, e, nil, d, idx, x, true)
}
func (o Core[T]) MaxAsync(c context.Context, s *compute.Stream, d view.Vector[T], idx view.Vector[int64], x view.Vector[T]) error {
	return o.extreme(c, s.Execution(), s, d, idx, x, true)
}
