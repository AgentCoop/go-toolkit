// Package scan provides inclusive and exclusive prefix scans in logical
// vector order, with optional segment boundaries in a resident int32 mask.
package scan

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type Number interface {
	float32 | float64 | complex64 | complex128 | int32 | int64 | uint32 | uint64
}
type Kind uint8

const (
	Sum Kind = iota
	Product
	Min
	Max
)

type Mode uint8

const (
	Inclusive Mode = iota
	Exclusive
)

type Options struct {
	Kind Kind
	Mode Mode
}

var ErrOptions = errors.New("compute/scan: invalid options")

type Kernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[int32], bool, Options) error
type Operations[T Number] struct{ Op execop.Pair[Kernel[T]] }

func define[T Number](s string) Operations[T] {
	return Operations[T]{execop.DefinePair[Kernel[T]]("scan.prefix", s)}
}

var f32 = define[float32]("f32")

func Float32() Operations[float32] { return f32 }

var f64 = define[float64]("f64")

func Float64() Operations[float64] { return f64 }

var c64 = define[complex64]("c64")

func Complex64() Operations[complex64] { return c64 }

var c128 = define[complex128]("c128")

func Complex128() Operations[complex128] { return c128 }

var i32 = define[int32]("i32")

func Int32() Operations[int32] { return i32 }

var i64 = define[int64]("i64")

func Int64() Operations[int64] { return i64 }
func (o Operations[T]) run(c context.Context, e *compute.Execution, s *compute.Stream, d, x view.Vector[T], heads view.Vector[int32], seg bool, opts Options) error {
	if opts.Kind > Max || opts.Mode > Exclusive {
		return ErrOptions
	}
	switch any(*new(T)).(type) {
	case complex64, complex128:
		if opts.Kind >= Min {
			return ErrOptions
		}
	}
	if d.Len() != x.Len() {
		return vector.ErrLengthMismatch
	}
	if d.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if d.Alias(x) == view.MayOverlap {
		return vector.ErrAliasing
	}
	args := []execop.Operand{d, x}
	if seg {
		if heads.Len() != x.Len() {
			return vector.ErrLengthMismatch
		}
		if d.Region().Overlaps(heads.Region()) {
			return vector.ErrAliasing
		}
		args = append(args, heads)
	}
	return execop.Invoke(c, e, s, o.Op, func(c context.Context, k compute.KernelContext, f Kernel[T]) error {
		return f(c, k, d, x, heads, seg, opts)
	}, args...)
}

// Prefix scans sum, product, minimum or maximum. Exact in-place alias is allowed.
func (o Operations[T]) Prefix(c context.Context, e *compute.Execution, d, x view.Vector[T], opts Options) error {
	return o.run(c, e, nil, d, x, view.Vector[int32]{}, false, opts)
}
func (o Operations[T]) PrefixAsync(c context.Context, s *compute.Stream, d, x view.Vector[T], opts Options) error {
	return o.run(c, s.Execution(), s, d, x, view.Vector[int32]{}, false, opts)
}

// Segmented resets before the first element and at every nonzero head flag.
func (o Operations[T]) Segmented(c context.Context, e *compute.Execution, d, x view.Vector[T], heads view.Vector[int32], opts Options) error {
	return o.run(c, e, nil, d, x, heads, true, opts)
}
func (o Operations[T]) SegmentedAsync(c context.Context, s *compute.Stream, d, x view.Vector[T], heads view.Vector[int32], opts Options) error {
	return o.run(c, s.Execution(), s, d, x, heads, true, opts)
}

var u32 = define[uint32]("u32")
var u64 = define[uint64]("u64")

func Uint32() Operations[uint32] { return u32 }
func Uint64() Operations[uint64] { return u64 }
