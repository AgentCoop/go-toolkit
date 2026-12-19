package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

func ewLoop(c context.Context, n, w int, f func(int)) error {
	return elementwiseBlocks(c, n, w, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			f(i)
		}
	})
}
func ewBool(b bool) int32 {
	if b {
		return 1
	}
	return 0
}
func ewParts[T vector.Number](x T) (float64, float64) {
	switch v := any(x).(type) {
	case float32:
		return float64(v), 0
	case float64:
		return v, 0
	case complex64:
		return float64(real(v)), float64(imag(v))
	default:
		z := any(x).(complex128)
		return real(z), imag(z)
	}
}
func registerBasicElementwise[T vector.Number](r *dispatch.Registry, o elementwise.BasicOperations[T], w int) error {
	key := numericKey[T](descriptor.Strided)
	a := elementwise.ArithmeticKernel[T](func(c context.Context, _ compute.KernelContext, d, x, y view.Vector[T], op elementwise.Arithmetic) error {
		return ewLoop(c, d.Len(), w, func(i int) {
			u, v := x.At(i), y.At(i)
			var z T
			switch op {
			case elementwise.AddKind:
				z = u + v
			case elementwise.SubKind:
				z = u - v
			case elementwise.MulKind:
				z = u * v
			case elementwise.DivKind:
				z = u / v
			}
			d.Set(i, z)
		})
	})
	if err := registerPair(r, key, o.ArithmeticOp.Sync, o.ArithmeticOp.Async, a); err != nil {
		return err
	}
	unary := elementwise.NumericUnaryKernel[T](func(c context.Context, _ compute.KernelContext, d, x view.Vector[T], op elementwise.NumericUnary) error {
		return ewLoop(c, d.Len(), w, func(i int) {
			u := x.At(i)
			var z T
			switch op {
			case elementwise.NegKind:
				z = -u
			case elementwise.SquareKind:
				z = u * u
			case elementwise.ConjKind:
				z = conjugate(u)
			case elementwise.ReciprocalKind:
				z = T(1) / u
			}
			d.Set(i, z)
		})
	})
	if err := registerPair(r, key, o.UnaryOp.Sync, o.UnaryOp.Async, unary); err != nil {
		return err
	}
	pred := elementwise.PredicateKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[int32], x view.Vector[T], op elementwise.Predicate) error {
		return ewLoop(c, d.Len(), w, func(i int) {
			u, v := ewParts(x.At(i))
			nan, inf := math.IsNaN(u) || math.IsNaN(v), math.IsInf(u, 0) || math.IsInf(v, 0)
			var z bool
			switch op {
			case elementwise.IsNaNKind:
				z = nan
			case elementwise.IsInfKind:
				z = inf
			case elementwise.IsFiniteKind:
				z = !nan && !inf
			case elementwise.NonZeroKind:
				z = u != 0 || v != 0
			}
			d.Set(i, ewBool(z))
		})
	})
	if err := registerPair(r, key, o.PredicateOp.Sync, o.PredicateOp.Async, pred); err != nil {
		return err
	}
	eq := elementwise.EqualityKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[int32], x, y view.Vector[T], not bool) error {
		return ewLoop(c, d.Len(), w, func(i int) { d.Set(i, ewBool((x.At(i) == y.At(i)) != not)) })
	})
	if err := registerPair(r, key, o.EqualOp.Sync, o.EqualOp.Async, eq); err != nil {
		return err
	}
	where := elementwise.WhereKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[T], m view.Vector[int32], x, y view.Vector[T]) error {
		return ewLoop(c, d.Len(), w, func(i int) {
			if m.At(i) != 0 {
				d.Set(i, x.At(i))
			} else {
				d.Set(i, y.At(i))
			}
		})
	})
	if err := registerPair(r, key, o.WhereOp.Sync, o.WhereOp.Async, where); err != nil {
		return err
	}
	comp := elementwise.ComponentKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[float64], x view.Vector[T], kind elementwise.Component) error {
		return ewLoop(c, d.Len(), w, func(i int) {
			u, v := ewParts(x.At(i))
			var z float64
			switch kind {
			case elementwise.MagnitudeKind:
				z = math.Hypot(u, v)
			case elementwise.RealKind:
				z = u
			case elementwise.ImagKind:
				z = v
			case elementwise.PhaseKind:
				z = math.Atan2(v, u)
			}
			d.Set(i, z)
		})
	})
	return registerPair(r, key, o.ComponentOp.Sync, o.ComponentOp.Async, comp)
}
func signReal(x float64) float64 {
	if math.IsNaN(x) || x == 0 {
		return x
	}
	return math.Copysign(1, x)
}
func reluReal(x float64) float64 {
	if x < 0 {
		return 0
	}
	return x
}
func sigmoidReal(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	v := math.Exp(x)
	return v / (1 + v)
}
func softplusReal(x float64) float64 { return math.Max(0, x) + math.Log1p(math.Exp(-math.Abs(x))) }
func siluReal(x float64) float64 {
	if math.IsInf(x, -1) {
		return math.Copysign(0, -1)
	}
	return x * sigmoidReal(x)
}
func realUnaryValue(x float64, kind elementwise.RealUnary) float64 {
	switch kind {
	case elementwise.CbrtKind:
		return math.Cbrt(x)
	case elementwise.RsqrtKind:
		return 1 / math.Sqrt(x)
	case elementwise.Exp2Kind:
		return math.Exp2(x)
	case elementwise.Expm1Kind:
		return math.Expm1(x)
	case elementwise.Log2Kind:
		return math.Log2(x)
	case elementwise.Log10Kind:
		return math.Log10(x)
	case elementwise.Log1pKind:
		return math.Log1p(x)
	case elementwise.SinKind:
		return math.Sin(x)
	case elementwise.CosKind:
		return math.Cos(x)
	case elementwise.TanKind:
		return math.Tan(x)
	case elementwise.AsinKind:
		return math.Asin(x)
	case elementwise.AcosKind:
		return math.Acos(x)
	case elementwise.AtanKind:
		return math.Atan(x)
	case elementwise.SinhKind:
		return math.Sinh(x)
	case elementwise.CoshKind:
		return math.Cosh(x)
	case elementwise.TanhKind:
		return math.Tanh(x)
	case elementwise.AsinhKind:
		return math.Asinh(x)
	case elementwise.AcoshKind:
		return math.Acosh(x)
	case elementwise.AtanhKind:
		return math.Atanh(x)
	case elementwise.FloorKind:
		return math.Floor(x)
	case elementwise.CeilKind:
		return math.Ceil(x)
	case elementwise.TruncKind:
		return math.Trunc(x)
	case elementwise.RoundKind:
		return math.Round(x)
	case elementwise.RoundEvenKind:
		return math.RoundToEven(x)
	case elementwise.SignKind:
		return signReal(x)
	case elementwise.ErfKind:
		return math.Erf(x)
	case elementwise.ErfcKind:
		return math.Erfc(x)
	case elementwise.GammaKind:
		return math.Gamma(x)
	case elementwise.ReLUKind:
		return reluReal(x)
	case elementwise.SigmoidKind:
		return sigmoidReal(x)
	case elementwise.SoftplusKind:
		return softplusReal(x)
	case elementwise.SiLUKind:
		return siluReal(x)
	}
	return math.NaN()
}
func realBinaryValue(x, y float64, kind elementwise.RealBinary) float64 {
	switch kind {
	case elementwise.MinimumKind:
		if math.IsNaN(x) || math.IsNaN(y) {
			return math.NaN()
		}
		return math.Min(x, y)
	case elementwise.MaximumKind:
		if math.IsNaN(x) || math.IsNaN(y) {
			return math.NaN()
		}
		return math.Max(x, y)
	case elementwise.ModKind:
		return math.Mod(x, y)
	case elementwise.RemainderKind:
		return math.Remainder(x, y)
	case elementwise.Atan2Kind:
		return math.Atan2(x, y)
	case elementwise.HypotKind:
		return math.Hypot(x, y)
	case elementwise.PowVectorKind:
		return math.Pow(x, y)
	case elementwise.CopySignKind:
		return math.Copysign(x, y)
	}
	return math.NaN()
}
func registerExtendedReal[T elementwise.Real](r *dispatch.Registry, o elementwise.ExtendedReal[T], w int) error {
	key := numericKey[T](descriptor.Strided)
	u := elementwise.RealUnaryKernel[T](func(c context.Context, _ compute.KernelContext, d, x view.Vector[T], op elementwise.RealUnary) error {
		return ewLoop(c, d.Len(), w, func(i int) { d.Set(i, T(realUnaryValue(float64(x.At(i)), op))) })
	})
	if err := registerPair(r, key, o.RealUnaryOp.Sync, o.RealUnaryOp.Async, u); err != nil {
		return err
	}
	b := elementwise.RealBinaryKernel[T](func(c context.Context, _ compute.KernelContext, d, x, y view.Vector[T], op elementwise.RealBinary) error {
		return ewLoop(c, d.Len(), w, func(i int) { d.Set(i, T(realBinaryValue(float64(x.At(i)), float64(y.At(i)), op))) })
	})
	if err := registerPair(r, key, o.RealBinaryOp.Sync, o.RealBinaryOp.Async, b); err != nil {
		return err
	}
	cmp := elementwise.CompareKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[int32], a, b view.Vector[T], op elementwise.Compare) error {
		return ewLoop(c, d.Len(), w, func(i int) {
			x, y := a.At(i), b.At(i)
			var v bool
			switch op {
			case elementwise.LessKind:
				v = x < y
			case elementwise.LessEqualKind:
				v = x <= y
			case elementwise.GreaterKind:
				v = x > y
			case elementwise.GreaterEqualKind:
				v = x >= y
			}
			d.Set(i, ewBool(v))
		})
	})
	return registerPair(r, key, o.CompareOp.Sync, o.CompareOp.Async, cmp)
}

func registerMask(r *dispatch.Registry, w int) error {
	o := elementwise.Mask()
	f := elementwise.MaskKernel(func(c context.Context, _ compute.KernelContext, d, x, y view.Vector[int32], op elementwise.Logical) error {
		return ewLoop(c, d.Len(), w, func(i int) {
			a, b := x.At(i) != 0, y.At(i) != 0
			var v bool
			switch op {
			case elementwise.AndKind:
				v = a && b
			case elementwise.OrKind:
				v = a || b
			case elementwise.XorKind:
				v = a != b
			case elementwise.NotKind:
				v = !a
			}
			d.Set(i, ewBool(v))
		})
	})
	return registerPair(r, numericKey[int32](descriptor.Strided), o.Op.Sync, o.Op.Async, f)
}
