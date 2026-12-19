package elementwise

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/view"
)

type RealUnary uint8

const (
	CbrtKind RealUnary = iota
	RsqrtKind
	Exp2Kind
	Expm1Kind
	Log2Kind
	Log10Kind
	Log1pKind
	SinKind
	CosKind
	TanKind
	AsinKind
	AcosKind
	AtanKind
	SinhKind
	CoshKind
	TanhKind
	AsinhKind
	AcoshKind
	AtanhKind
	FloorKind
	CeilKind
	TruncKind
	RoundKind
	RoundEvenKind
	SignKind
	ErfKind
	ErfcKind
	GammaKind
	ReLUKind
	SigmoidKind
	SoftplusKind
	SiLUKind
)

type RealBinary uint8

const (
	MinimumKind RealBinary = iota
	MaximumKind
	ModKind
	RemainderKind
	Atan2Kind
	HypotKind
	PowVectorKind
	CopySignKind
)

type Compare uint8

const (
	LessKind Compare = iota
	LessEqualKind
	GreaterKind
	GreaterEqualKind
)

type RealUnaryKernel[T Real] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], RealUnary) error
type RealBinaryKernel[T Real] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[T], RealBinary) error
type CompareKernel[T Real] func(context.Context, compute.KernelContext, view.Vector[int32], view.Vector[T], view.Vector[T], Compare) error
type ExtendedReal[T Real] struct {
	RealUnaryOp  execop.Pair[RealUnaryKernel[T]]
	RealBinaryOp execop.Pair[RealBinaryKernel[T]]
	CompareOp    execop.Pair[CompareKernel[T]]
}

func extendedReal[T Real](s string) ExtendedReal[T] {
	return ExtendedReal[T]{execop.DefinePair[RealUnaryKernel[T]]("elementwise.real_unary", s), execop.DefinePair[RealBinaryKernel[T]]("elementwise.real_binary", s), execop.DefinePair[CompareKernel[T]]("elementwise.compare", s)}
}
func (o ExtendedReal[T]) applyUnary(c context.Context, e *compute.Execution, s *compute.Stream, d, x view.Vector[T], kind RealUnary) error {
	if err := valueOutput(d, x); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.RealUnaryOp, func(c context.Context, k compute.KernelContext, f RealUnaryKernel[T]) error {
		return f(c, k, d, x, kind)
	}, d, x)
}
func (o ExtendedReal[T]) applyBinary(c context.Context, e *compute.Execution, s *compute.Stream, d, x, y view.Vector[T], kind RealBinary) error {
	if err := valueOutput(d, x, y); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.RealBinaryOp, func(c context.Context, k compute.KernelContext, f RealBinaryKernel[T]) error {
		return f(c, k, d, x, y, kind)
	}, d, x, y)
}
func (o ExtendedReal[T]) compare(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[int32], x, y view.Vector[T], kind Compare) error {
	if err := mixedOutput(d, x); err != nil {
		return err
	}
	if err := mixedOutput(d, y); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.CompareOp, func(c context.Context, k compute.KernelContext, f CompareKernel[T]) error {
		return f(c, k, d, x, y, kind)
	}, x, y, d)
}

// Cbrt performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Cbrt(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, CbrtKind)
}
func (o ExtendedReal[T]) CbrtAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, CbrtKind)
}

// Rsqrt performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Rsqrt(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, RsqrtKind)
}
func (o ExtendedReal[T]) RsqrtAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, RsqrtKind)
}

// Exp2 performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Exp2(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, Exp2Kind)
}
func (o ExtendedReal[T]) Exp2Async(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, Exp2Kind)
}

// Expm1 performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Expm1(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, Expm1Kind)
}
func (o ExtendedReal[T]) Expm1Async(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, Expm1Kind)
}

// Log2 performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Log2(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, Log2Kind)
}
func (o ExtendedReal[T]) Log2Async(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, Log2Kind)
}

// Log10 performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Log10(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, Log10Kind)
}
func (o ExtendedReal[T]) Log10Async(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, Log10Kind)
}

// Log1p performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Log1p(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, Log1pKind)
}
func (o ExtendedReal[T]) Log1pAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, Log1pKind)
}

// Sin performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Sin(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, SinKind)
}
func (o ExtendedReal[T]) SinAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, SinKind)
}

// Cos performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Cos(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, CosKind)
}
func (o ExtendedReal[T]) CosAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, CosKind)
}

// Tan performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Tan(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, TanKind)
}
func (o ExtendedReal[T]) TanAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, TanKind)
}

// Asin performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Asin(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, AsinKind)
}
func (o ExtendedReal[T]) AsinAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, AsinKind)
}

// Acos performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Acos(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, AcosKind)
}
func (o ExtendedReal[T]) AcosAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, AcosKind)
}

// Atan performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Atan(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, AtanKind)
}
func (o ExtendedReal[T]) AtanAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, AtanKind)
}

// Sinh performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Sinh(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, SinhKind)
}
func (o ExtendedReal[T]) SinhAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, SinhKind)
}

// Cosh performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Cosh(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, CoshKind)
}
func (o ExtendedReal[T]) CoshAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, CoshKind)
}

// Tanh performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Tanh(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, TanhKind)
}
func (o ExtendedReal[T]) TanhAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, TanhKind)
}

// Asinh performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Asinh(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, AsinhKind)
}
func (o ExtendedReal[T]) AsinhAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, AsinhKind)
}

// Acosh performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Acosh(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, AcoshKind)
}
func (o ExtendedReal[T]) AcoshAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, AcoshKind)
}

// Atanh performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Atanh(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, AtanhKind)
}
func (o ExtendedReal[T]) AtanhAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, AtanhKind)
}

// Floor performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Floor(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, FloorKind)
}
func (o ExtendedReal[T]) FloorAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, FloorKind)
}

// Ceil performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Ceil(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, CeilKind)
}
func (o ExtendedReal[T]) CeilAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, CeilKind)
}

// Trunc performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Trunc(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, TruncKind)
}
func (o ExtendedReal[T]) TruncAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, TruncKind)
}

// Round performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Round(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, RoundKind)
}
func (o ExtendedReal[T]) RoundAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, RoundKind)
}

// RoundEven performs the corresponding element-wise operation.
func (o ExtendedReal[T]) RoundEven(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, RoundEvenKind)
}
func (o ExtendedReal[T]) RoundEvenAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, RoundEvenKind)
}

// Sign performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Sign(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, SignKind)
}
func (o ExtendedReal[T]) SignAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, SignKind)
}

// Erf performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Erf(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, ErfKind)
}
func (o ExtendedReal[T]) ErfAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, ErfKind)
}

// Erfc performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Erfc(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, ErfcKind)
}
func (o ExtendedReal[T]) ErfcAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, ErfcKind)
}

// Gamma performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Gamma(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, GammaKind)
}
func (o ExtendedReal[T]) GammaAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, GammaKind)
}

// ReLU performs the corresponding element-wise operation.
func (o ExtendedReal[T]) ReLU(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, ReLUKind)
}
func (o ExtendedReal[T]) ReLUAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, ReLUKind)
}

// Sigmoid performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Sigmoid(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, SigmoidKind)
}
func (o ExtendedReal[T]) SigmoidAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, SigmoidKind)
}

// Softplus performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Softplus(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, SoftplusKind)
}
func (o ExtendedReal[T]) SoftplusAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, SoftplusKind)
}

// SiLU performs the corresponding element-wise operation.
func (o ExtendedReal[T]) SiLU(c context.Context, e *compute.Execution, d, x view.Vector[T]) error {
	return o.applyUnary(c, e, nil, d, x, SiLUKind)
}
func (o ExtendedReal[T]) SiLUAsync(c context.Context, s *compute.Stream, d, x view.Vector[T]) error {
	return o.applyUnary(c, s.Execution(), s, d, x, SiLUKind)
}

// Minimum performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Minimum(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, e, nil, d, x, y, MinimumKind)
}
func (o ExtendedReal[T]) MinimumAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, s.Execution(), s, d, x, y, MinimumKind)
}

// Maximum performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Maximum(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, e, nil, d, x, y, MaximumKind)
}
func (o ExtendedReal[T]) MaximumAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, s.Execution(), s, d, x, y, MaximumKind)
}

// Mod performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Mod(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, e, nil, d, x, y, ModKind)
}
func (o ExtendedReal[T]) ModAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, s.Execution(), s, d, x, y, ModKind)
}

// Remainder performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Remainder(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, e, nil, d, x, y, RemainderKind)
}
func (o ExtendedReal[T]) RemainderAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, s.Execution(), s, d, x, y, RemainderKind)
}

// Atan2 performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Atan2(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, e, nil, d, x, y, Atan2Kind)
}
func (o ExtendedReal[T]) Atan2Async(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, s.Execution(), s, d, x, y, Atan2Kind)
}

// Hypot performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Hypot(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, e, nil, d, x, y, HypotKind)
}
func (o ExtendedReal[T]) HypotAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, s.Execution(), s, d, x, y, HypotKind)
}

// PowVector performs the corresponding element-wise operation.
func (o ExtendedReal[T]) PowVector(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, e, nil, d, x, y, PowVectorKind)
}
func (o ExtendedReal[T]) PowVectorAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, s.Execution(), s, d, x, y, PowVectorKind)
}

// CopySign performs the corresponding element-wise operation.
func (o ExtendedReal[T]) CopySign(c context.Context, e *compute.Execution, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, e, nil, d, x, y, CopySignKind)
}
func (o ExtendedReal[T]) CopySignAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[T]) error {
	return o.applyBinary(c, s.Execution(), s, d, x, y, CopySignKind)
}

// Less performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Less(c context.Context, e *compute.Execution, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.compare(c, e, nil, d, x, y, LessKind)
}
func (o ExtendedReal[T]) LessAsync(c context.Context, s *compute.Stream, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.compare(c, s.Execution(), s, d, x, y, LessKind)
}

// LessEqual performs the corresponding element-wise operation.
func (o ExtendedReal[T]) LessEqual(c context.Context, e *compute.Execution, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.compare(c, e, nil, d, x, y, LessEqualKind)
}
func (o ExtendedReal[T]) LessEqualAsync(c context.Context, s *compute.Stream, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.compare(c, s.Execution(), s, d, x, y, LessEqualKind)
}

// Greater performs the corresponding element-wise operation.
func (o ExtendedReal[T]) Greater(c context.Context, e *compute.Execution, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.compare(c, e, nil, d, x, y, GreaterKind)
}
func (o ExtendedReal[T]) GreaterAsync(c context.Context, s *compute.Stream, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.compare(c, s.Execution(), s, d, x, y, GreaterKind)
}

// GreaterEqual performs the corresponding element-wise operation.
func (o ExtendedReal[T]) GreaterEqual(c context.Context, e *compute.Execution, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.compare(c, e, nil, d, x, y, GreaterEqualKind)
}
func (o ExtendedReal[T]) GreaterEqualAsync(c context.Context, s *compute.Stream, d view.Vector[int32], x, y view.Vector[T]) error {
	return o.compare(c, s.Execution(), s, d, x, y, GreaterEqualKind)
}
