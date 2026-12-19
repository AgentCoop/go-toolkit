package elementwise

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// BasicOperations provides out-of-place arithmetic and predicates for real
// and complex vectors. Exactly aliased value inputs are allowed.
type BasicOperations[T vector.Number] struct {
	ArithmeticOp execop.Pair[ArithmeticKernel[T]]
	UnaryOp      execop.Pair[NumericUnaryKernel[T]]
	PredicateOp  execop.Pair[PredicateKernel[T]]
	EqualOp      execop.Pair[EqualityKernel[T]]
	WhereOp      execop.Pair[WhereKernel[T]]
	ComponentOp  execop.Pair[ComponentKernel[T]]
}
type Arithmetic uint8

const (
	AddKind Arithmetic = iota
	SubKind
	MulKind
	DivKind
)

type NumericUnary uint8

const (
	NegKind NumericUnary = iota
	SquareKind
	ConjKind
	ReciprocalKind
)

type Predicate uint8

const (
	IsNaNKind Predicate = iota
	IsInfKind
	IsFiniteKind
	NonZeroKind
)

type Component uint8

const (
	MagnitudeKind Component = iota
	RealKind
	ImagKind
	PhaseKind
)

type ArithmeticKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[T], Arithmetic) error
type NumericUnaryKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], NumericUnary) error
type PredicateKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[int32], view.Vector[T], Predicate) error
type EqualityKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[int32], view.Vector[T], view.Vector[T], bool) error
type WhereKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[int32], view.Vector[T], view.Vector[T]) error
type ComponentKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[float64], view.Vector[T], Component) error

func basic[T vector.Number](s string) BasicOperations[T] {
	return BasicOperations[T]{
		execop.DefinePair[ArithmeticKernel[T]]("elementwise.arithmetic", s),
		execop.DefinePair[NumericUnaryKernel[T]]("elementwise.numeric_unary", s),
		execop.DefinePair[PredicateKernel[T]]("elementwise.predicate", s),
		execop.DefinePair[EqualityKernel[T]]("elementwise.equality", s),
		execop.DefinePair[WhereKernel[T]]("elementwise.where", s),
		execop.DefinePair[ComponentKernel[T]]("elementwise.component", s),
	}
}

var basicC64 = basic[complex64]("c64")
var basicC128 = basic[complex128]("c128")

func Complex64() BasicOperations[complex64]   { return basicC64 }
func Complex128() BasicOperations[complex128] { return basicC128 }

func valueOutput[T view.Scalar](d view.Vector[T], inputs ...view.Vector[T]) error {
	if d.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	for _, x := range inputs {
		if d.Len() != x.Len() {
			return vector.ErrLengthMismatch
		}
		if d.Alias(x) == view.MayOverlap {
			return vector.ErrAliasing
		}
	}
	return nil
}
func mixedOutput[D, X view.Scalar](d view.Vector[D], x view.Vector[X]) error {
	if d.Len() != x.Len() {
		return vector.ErrLengthMismatch
	}
	if d.MaySelfOverlap() {
		return vector.ErrOverlappingOutput
	}
	if d.Region().Overlaps(x.Region()) {
		return vector.ErrAliasing
	}
	return nil
}
func (o BasicOperations[T]) arith(c context.Context, e *compute.Execution, s *compute.Stream, d, x, y view.Vector[T], kind Arithmetic) error {
	if err := valueOutput(d, x, y); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.ArithmeticOp, func(c context.Context, k compute.KernelContext, f ArithmeticKernel[T]) error {
		return f(c, k, d, x, y, kind)
	}, d, x, y)
}
func (o BasicOperations[T]) unary(c context.Context, e *compute.Execution, s *compute.Stream, d, x view.Vector[T], kind NumericUnary) error {
	if err := valueOutput(d, x); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.UnaryOp, func(c context.Context, k compute.KernelContext, f NumericUnaryKernel[T]) error {
		return f(c, k, d, x, kind)
	}, d, x)
}
func (o BasicOperations[T]) pred(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[int32], x view.Vector[T], kind Predicate) error {
	if err := mixedOutput(d, x); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.PredicateOp, func(c context.Context, k compute.KernelContext, f PredicateKernel[T]) error {
		return f(c, k, d, x, kind)
	}, x, d)
}
func (o BasicOperations[T]) equality(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[int32], x, y view.Vector[T], not bool) error {
	if err := mixedOutput(d, x); err != nil {
		return err
	}
	if err := mixedOutput(d, y); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.EqualOp, func(c context.Context, k compute.KernelContext, f EqualityKernel[T]) error {
		return f(c, k, d, x, y, not)
	}, x, y, d)
}
func (o BasicOperations[T]) where(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[T], mask view.Vector[int32], x, y view.Vector[T]) error {
	if err := valueOutput(d, x, y); err != nil {
		return err
	}
	if err := mixedOutput(d, mask); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.WhereOp, func(c context.Context, k compute.KernelContext, f WhereKernel[T]) error {
		return f(c, k, d, mask, x, y)
	}, d, mask, x, y)
}
func (o BasicOperations[T]) component(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[float64], x view.Vector[T], kind Component) error {
	if err := mixedOutput(d, x); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.ComponentOp, func(c context.Context, k compute.KernelContext, f ComponentKernel[T]) error {
		return f(c, k, d, x, kind)
	}, x, d)
}

// Add performs the corresponding element-wise operation.
func (o BasicOperations[T]) Add(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.arith(c, e, nil, d, x, y, AddKind)
}
func (o BasicOperations[T]) AddAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.arith(c, s.Execution(), s, d, x, y, AddKind)
}

// Sub performs the corresponding element-wise operation.
func (o BasicOperations[T]) Sub(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.arith(c, e, nil, d, x, y, SubKind)
}
func (o BasicOperations[T]) SubAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.arith(c, s.Execution(), s, d, x, y, SubKind)
}

// Mul performs the corresponding element-wise operation.
func (o BasicOperations[T]) Mul(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.arith(c, e, nil, d, x, y, MulKind)
}
func (o BasicOperations[T]) MulAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.arith(c, s.Execution(), s, d, x, y, MulKind)
}

// Div performs the corresponding element-wise operation.
func (o BasicOperations[T]) Div(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.arith(c, e, nil, d, x, y, DivKind)
}
func (o BasicOperations[T]) DivAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.arith(c, s.Execution(), s, d, x, y, DivKind)
}

// Neg performs the corresponding element-wise operation.
func (o BasicOperations[T]) Neg(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.unary(c, e, nil, d, x, NegKind)
}
func (o BasicOperations[T]) NegAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.unary(c, s.Execution(), s, d, x, NegKind)
}

// Square performs the corresponding element-wise operation.
func (o BasicOperations[T]) Square(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.unary(c, e, nil, d, x, SquareKind)
}
func (o BasicOperations[T]) SquareAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.unary(c, s.Execution(), s, d, x, SquareKind)
}

// Conj performs the corresponding element-wise operation.
func (o BasicOperations[T]) Conj(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.unary(c, e, nil, d, x, ConjKind)
}
func (o BasicOperations[T]) ConjAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.unary(c, s.Execution(), s, d, x, ConjKind)
}

// Reciprocal performs the corresponding element-wise operation.
func (o BasicOperations[T]) Reciprocal(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.unary(c, e, nil, d, x, ReciprocalKind)
}
func (o BasicOperations[T]) ReciprocalAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.unary(c, s.Execution(), s, d, x, ReciprocalKind)
}

// IsNaN performs the corresponding element-wise operation.
func (o BasicOperations[T]) IsNaN(c context.Context, e *compute.Execution, d view.Vector[int32], x view.Vector[T]) error {
	return o.pred(c, e, nil, d, x, IsNaNKind)
}
func (o BasicOperations[T]) IsNaNAsync(c context.Context, s *compute.Stream, d view.Vector[int32], x view.Vector[T]) error {
	return o.pred(c, s.Execution(), s, d, x, IsNaNKind)
}

// IsInf performs the corresponding element-wise operation.
func (o BasicOperations[T]) IsInf(c context.Context, e *compute.Execution, d view.Vector[int32], x view.Vector[T]) error {
	return o.pred(c, e, nil, d, x, IsInfKind)
}
func (o BasicOperations[T]) IsInfAsync(c context.Context, s *compute.Stream, d view.Vector[int32], x view.Vector[T]) error {
	return o.pred(c, s.Execution(), s, d, x, IsInfKind)
}

// IsFinite performs the corresponding element-wise operation.
func (o BasicOperations[T]) IsFinite(c context.Context, e *compute.Execution, d view.Vector[int32], x view.Vector[T]) error {
	return o.pred(c, e, nil, d, x, IsFiniteKind)
}
func (o BasicOperations[T]) IsFiniteAsync(c context.Context, s *compute.Stream, d view.Vector[int32], x view.Vector[T]) error {
	return o.pred(c, s.Execution(), s, d, x, IsFiniteKind)
}

// NonZero performs the corresponding element-wise operation.
func (o BasicOperations[T]) NonZero(c context.Context, e *compute.Execution, d view.Vector[int32], x view.Vector[T]) error {
	return o.pred(c, e, nil, d, x, NonZeroKind)
}
func (o BasicOperations[T]) NonZeroAsync(c context.Context, s *compute.Stream, d view.Vector[int32], x view.Vector[T]) error {
	return o.pred(c, s.Execution(), s, d, x, NonZeroKind)
}

// Equal performs the corresponding element-wise operation.
func (o BasicOperations[T]) Equal(c context.Context, e *compute.Execution, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.equality(c, e, nil, d, x, y, false)
}
func (o BasicOperations[T]) EqualAsync(c context.Context, s *compute.Stream, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.equality(c, s.Execution(), s, d, x, y, false)
}

// NotEqual performs the corresponding element-wise operation.
func (o BasicOperations[T]) NotEqual(c context.Context, e *compute.Execution, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.equality(c, e, nil, d, x, y, true)
}
func (o BasicOperations[T]) NotEqualAsync(c context.Context, s *compute.Stream, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.equality(c, s.Execution(), s, d, x, y, true)
}

// Where performs the corresponding element-wise operation.
func (o BasicOperations[T]) Where(c context.Context, e *compute.Execution, d view.Vector[T], mask view.Vector[int32], x, y view.Vector[T]) error {
	return o.where(c, e, nil, d, mask, x, y)
}
func (o BasicOperations[T]) WhereAsync(c context.Context, s *compute.Stream, d view.Vector[T], mask view.Vector[int32], x, y view.Vector[T]) error {
	return o.where(c, s.Execution(), s, d, mask, x, y)
}

// Magnitude performs the corresponding element-wise operation.
func (o BasicOperations[T]) Magnitude(c context.Context, e *compute.Execution, d view.Vector[float64], x view.Vector[T]) error {
	return o.component(c, e, nil, d, x, MagnitudeKind)
}
func (o BasicOperations[T]) MagnitudeAsync(c context.Context, s *compute.Stream, d view.Vector[float64], x view.Vector[T]) error {
	return o.component(c, s.Execution(), s, d, x, MagnitudeKind)
}

// Real performs the corresponding element-wise operation.
func (o BasicOperations[T]) Real(c context.Context, e *compute.Execution, d view.Vector[float64], x view.Vector[T]) error {
	return o.component(c, e, nil, d, x, RealKind)
}
func (o BasicOperations[T]) RealAsync(c context.Context, s *compute.Stream, d view.Vector[float64], x view.Vector[T]) error {
	return o.component(c, s.Execution(), s, d, x, RealKind)
}

// Imag performs the corresponding element-wise operation.
func (o BasicOperations[T]) Imag(c context.Context, e *compute.Execution, d view.Vector[float64], x view.Vector[T]) error {
	return o.component(c, e, nil, d, x, ImagKind)
}
func (o BasicOperations[T]) ImagAsync(c context.Context, s *compute.Stream, d view.Vector[float64], x view.Vector[T]) error {
	return o.component(c, s.Execution(), s, d, x, ImagKind)
}

// Phase performs the corresponding element-wise operation.
func (o BasicOperations[T]) Phase(c context.Context, e *compute.Execution, d view.Vector[float64], x view.Vector[T]) error {
	return o.component(c, e, nil, d, x, PhaseKind)
}
func (o BasicOperations[T]) PhaseAsync(c context.Context, s *compute.Stream, d view.Vector[float64], x view.Vector[T]) error {
	return o.component(c, s.Execution(), s, d, x, PhaseKind)
}
