package vector

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/view"
	"math"
	"math/cmplx"
)

type RotationKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], T, T, T, T) error
type IAMAXKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T]) (int, error)
type IAMAXIntoKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[int64]) error
type RealScaleKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], float64) error
type DSDOTIntoKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[float64]) error
type SDSDOTIntoKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[float32], float32) error
type MixedDotKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T]) (float64, error)
type BLASOperations[T Number] struct {
	ROTGIntoOp, ROTMGIntoOp       execop.Pair[RotationGeneratorKernel[T]]
	ROTFromOp, ROTMFromOp         execop.Pair[ResidentRotationKernel[T]]
	RealScaleOp, RealScaleAsyncOp dispatch.Operation[RealScaleKernel[T]]
	DSDOTAsyncOp                  dispatch.Operation[DSDOTIntoKernel[T]]
	SDSDOTAsyncOp                 dispatch.Operation[SDSDOTIntoKernel[T]]
	RotateOp, RotateAsyncOp       dispatch.Operation[RotationKernel[T]]
	IAMAXOp                       dispatch.Operation[IAMAXKernel[T]]
	IAMAXAsyncOp                  dispatch.Operation[IAMAXIntoKernel[T]]
	ASUMOp                        dispatch.Operation[NormKernel[T]]
	ASUMAsyncOp                   dispatch.Operation[NormIntoKernel[T]]
	DSDOTOp                       dispatch.Operation[MixedDotKernel[T]]
}

func defineBLAS[T Number](s string) BLASOperations[T] {
	name := func(n string) string { return "vector." + n + "." + s }
	return BLASOperations[T]{
		ROTGIntoOp: execop.DefinePair[RotationGeneratorKernel[T]]("vector.rotg_into", s), ROTMGIntoOp: execop.DefinePair[RotationGeneratorKernel[T]]("vector.rotmg_into", s),
		ROTFromOp: execop.DefinePair[ResidentRotationKernel[T]]("vector.rot_from", s), ROTMFromOp: execop.DefinePair[ResidentRotationKernel[T]]("vector.rotm_from", s),
		RealScaleOp: dispatch.Define[RealScaleKernel[T]](name("scale_real")), RealScaleAsyncOp: dispatch.Define[RealScaleKernel[T]](name("scale_real.async")),
		DSDOTAsyncOp: dispatch.Define[DSDOTIntoKernel[T]](name("dsdot.async")), SDSDOTAsyncOp: dispatch.Define[SDSDOTIntoKernel[T]](name("sdsdot.async")),
		RotateOp: dispatch.Define[RotationKernel[T]](name("rotate")), RotateAsyncOp: dispatch.Define[RotationKernel[T]](name("rotate.async")),
		IAMAXOp: dispatch.Define[IAMAXKernel[T]](name("iamax")), IAMAXAsyncOp: dispatch.Define[IAMAXIntoKernel[T]](name("iamax.async")),
		ASUMOp: dispatch.Define[NormKernel[T]](name("asum")), ASUMAsyncOp: dispatch.Define[NormIntoKernel[T]](name("asum.async")),
		DSDOTOp: dispatch.Define[MixedDotKernel[T]](name("dsdot")),
	}
}

// IAMAX returns the first zero-based index maximizing BLAS absolute value:
// abs(x) for real inputs and abs(real(x))+abs(imag(x)) for complex inputs.
// Empty vectors return ErrEmptyReduction, and NaN takes precedence.
func (o Operations[T]) IAMAX(ctx context.Context, e *compute.Execution, x view.Vector[T]) (int, error) {
	if err := validate(ctx, e, false, x); err != nil {
		return 0, err
	}
	if x.Len() == 0 {
		return 0, ErrEmptyReduction
	}
	return execute(ctx, e, o.IAMAXOp, func(c context.Context, k compute.KernelContext, f IAMAXKernel[T]) (int, error) { return f(c, k, x) }, x)
}

// IAMAXAsync writes the index into a resident int64 scalar.
func (o Operations[T]) IAMAXAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], out view.Vector[int64]) error {
	e := s.Execution()
	if err := validate(ctx, e, false, x); err != nil {
		return err
	}
	if x.Len() == 0 {
		return ErrEmptyReduction
	}
	if err := out.ValidateFor(e); err != nil {
		return err
	}
	if out.Len() != 1 {
		return ErrLengthMismatch
	}
	if out.Region().Overlaps(x.Region()) {
		return ErrAliasing
	}
	return submitScalar(ctx, s, o.IAMAXAsyncOp, func(c context.Context, k compute.KernelContext, f IAMAXIntoKernel[T]) error { return f(c, k, x, out) }, vectorOperand(x), vectorOperand(out))
}

// ASUM returns the BLAS absolute sum (not the complex Euclidean L1 norm).
func (o Operations[T]) ASUM(ctx context.Context, e *compute.Execution, x view.Vector[T]) (float64, error) {
	return o.norm(ctx, e, o.ASUMOp, x)
}
func (o Operations[T]) ASUMAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], out view.Vector[float64]) error {
	return o.normAsync(ctx, s, o.ASUMAsyncOp, x, out)
}

// DSDOT multiplies and accumulates float32 vectors in float64 precision.
func (o Operations[T]) DSDOT(ctx context.Context, e *compute.Execution, x, y view.Vector[T]) (float64, error) {
	if err := validate(ctx, e, false, x, y); err != nil {
		return 0, err
	}
	return execute(ctx, e, o.DSDOTOp, func(c context.Context, k compute.KernelContext, f MixedDotKernel[T]) (float64, error) {
		return f(c, k, x, y)
	}, x, y)
}

// SDSDOT adds a float32 bias to the double-precision dot, rounding once.
func (o Operations[T]) SDSDOT(ctx context.Context, e *compute.Execution, x, y view.Vector[T], bias float32) (float32, error) {
	v, err := o.DSDOT(ctx, e, x, y)
	if err != nil {
		return 0, err
	}
	return float32(v + float64(bias)), nil
}

func blasReal[T Number](v float64) T {
	var z T
	switch any(z).(type) {
	case float32:
		return any(float32(v)).(T)
	case float64:
		return any(v).(T)
	case complex64:
		return any(complex(float32(v), float32(0))).(T)
	default:
		return any(complex(v, 0)).(T)
	}
}
func blasConj[T Number](v T) T {
	switch x := any(v).(type) {
	case complex64:
		return any(complex(real(x), -imag(x))).(T)
	case complex128:
		return any(cmplx.Conj(x)).(T)
	default:
		return v
	}
}
func (o Operations[T]) rotate(ctx context.Context, e *compute.Execution, s *compute.Stream, x, y view.Vector[T], a, b, c, d T) error {
	if err := validate(ctx, e, true, x, y); err != nil {
		return err
	}
	if y.MaySelfOverlap() {
		return ErrOverlappingOutput
	}
	if x.Alias(y) != view.Disjoint {
		return ErrAliasing
	}
	if s != nil {
		return submit(ctx, s, o.RotateAsyncOp, func(c0 context.Context, k compute.KernelContext, f RotationKernel[T]) error {
			return f(c0, k, x, y, a, b, c, d)
		}, x, y)
	}
	_, err := execute(ctx, e, o.RotateOp, func(c0 context.Context, k compute.KernelContext, f RotationKernel[T]) (struct{}, error) {
		return struct{}{}, f(c0, k, x, y, a, b, c, d)
	}, x, y)
	return err
}

// ROT simultaneously applies x'=c*x+s*y and y'=c*y-conj(s)*x.
func (o Operations[T]) ROT(ctx context.Context, e *compute.Execution, x, y view.Vector[T], c float64, s T) error {
	a := blasReal[T](c)
	return o.rotate(ctx, e, nil, x, y, a, s, -blasConj(s), a)
}
func (o Operations[T]) ROTAsync(ctx context.Context, stream *compute.Stream, x, y view.Vector[T], c float64, s T) error {
	a := blasReal[T](c)
	return o.rotate(ctx, stream.Execution(), stream, x, y, a, s, -blasConj(s), a)
}

// ModifiedRotation uses the four explicit coefficients, including the
// implicit zeros and ones of the BLAS flag representation.
type ModifiedRotation struct{ H11, H12, H21, H22 float64 }

var ErrRotation = errors.New("compute/ops/vector: invalid rotation parameters")

// ROTM applies a modified real Givens rotation. It is defined only for real types.
func (o Operations[T]) ROTM(ctx context.Context, e *compute.Execution, x, y view.Vector[T], h ModifiedRotation) error {
	if view.DTypeOf[T]().IsComplex() {
		return ErrRotation
	}
	return o.rotate(ctx, e, nil, x, y, blasReal[T](h.H11), blasReal[T](h.H12), blasReal[T](h.H21), blasReal[T](h.H22))
}
func (o Operations[T]) ROTMAsync(ctx context.Context, s *compute.Stream, x, y view.Vector[T], h ModifiedRotation) error {
	if view.DTypeOf[T]().IsComplex() {
		return ErrRotation
	}
	return o.rotate(ctx, s.Execution(), s, x, y, blasReal[T](h.H11), blasReal[T](h.H12), blasReal[T](h.H21), blasReal[T](h.H22))
}

// GivensRotation is a scalar parameter result. Z is the classical real
// auxiliary coefficient and is zero for complex rotations.
type GivensRotation[T Number] struct {
	C       float64
	S, R, Z T
}

// ROTG generates scalar Givens rotation parameters, without device access.
// Its norm is scaled before squaring to avoid avoidable overflow.
func ROTG[T Number](a, b T) GivensRotation[T] {
	if view.DTypeOf[T]().IsComplex() {
		toComplex := func(t T) complex128 {
			switch v := any(t).(type) {
			case complex64:
				return complex128(v)
			case complex128:
				return v
			}
			return 0
		}
		fromComplex := func(v complex128) T {
			var t T
			if _, ok := any(t).(complex64); ok {
				return any(complex64(v)).(T)
			}
			return any(v).(T)
		}
		x, y := toComplex(a), toComplex(b)
		if y == 0 {
			return GivensRotation[T]{C: 1, R: a}
		}
		if x == 0 {
			return GivensRotation[T]{S: blasReal[T](1), R: b}
		}
		scale := max(math.Abs(real(x)), math.Abs(imag(x)), math.Abs(real(y)), math.Abs(imag(y)))
		xs, ys := complex(real(x)/scale, imag(x)/scale), complex(real(y)/scale, imag(y)/scale)
		ax, ay := cmplx.Abs(xs), cmplx.Abs(ys)
		norm := math.Hypot(ax, ay)
		// Compute phase from x directly when the common scale underflows xs.
		xscale := max(math.Abs(real(x)), math.Abs(imag(x)))
		phase := complex(real(x)/xscale, imag(x)/xscale)
		phase /= complex(cmplx.Abs(phase), 0)
		rr := phase * complex(norm, 0)
		return GivensRotation[T]{C: ax / norm, S: fromComplex(phase * cmplx.Conj(ys) / complex(norm, 0)), R: fromComplex(complex(real(rr)*scale, imag(rr)*scale))}
	}
	toReal := func(t T) float64 {
		switch v := any(t).(type) {
		case float32:
			return float64(v)
		case float64:
			return v
		}
		return 0
	}
	x, y := toReal(a), toReal(b)
	scale := max(math.Abs(x), math.Abs(y))
	if scale == 0 {
		return GivensRotation[T]{C: 1}
	}
	sign := y
	if math.Abs(x) > math.Abs(y) {
		sign = x
	}
	norm := math.Copysign(math.Hypot(x/scale, y/scale), sign)
	c, s := (x/scale)/norm, (y/scale)/norm
	z := 1.0
	if math.Abs(x) > math.Abs(y) {
		z = s
	} else if c != 0 {
		z = 1 / c
	}
	return GivensRotation[T]{C: c, S: blasReal[T](s), R: blasReal[T](scale * norm), Z: blasReal[T](z)}
}

// ROTMG constructs a real modified Givens rotation and its updated diagonal
// scaling coefficients and x1. The returned matrix is fully expanded.
func ROTMG(d1, d2, x1, y1 float64) (dd1, dd2, xx1 float64, h ModifiedRotation, err error) {
	finite := func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
	if !finite(d1) || !finite(d2) || !finite(x1) || !finite(y1) {
		return 0, 0, 0, h, ErrRotation
	}
	if d1 < 0 {
		return 0, 0, 0, h, nil
	}
	p2 := d2 * y1
	if p2 == 0 {
		return d1, d2, x1, ModifiedRotation{H11: 1, H22: 1}, nil
	}
	p1 := d1 * x1
	q1, q2 := p1*x1, p2*y1
	if !finite(q1) || !finite(q2) {
		return 0, 0, 0, h, ErrRotation
	}
	if math.Abs(q1) > math.Abs(q2) {
		h = ModifiedRotation{H11: 1, H22: 1, H21: -y1 / x1, H12: p2 / p1}
		u := 1 - h.H12*h.H21
		if u <= 0 {
			return 0, 0, 0, ModifiedRotation{}, nil
		}
		d1 /= u
		d2 /= u
		x1 *= u
	} else {
		if q2 < 0 {
			return 0, 0, 0, h, nil
		}
		h = ModifiedRotation{H11: p1 / p2, H12: 1, H21: -1, H22: x1 / y1}
		u := 1 + h.H11*h.H22
		d1, d2 = d2/u, d1/u
		x1 = y1 * u
	}
	if !finite(d1) || !finite(d2) || !finite(x1) {
		return 0, 0, 0, ModifiedRotation{}, ErrRotation
	}
	const gam = 4096.0
	const gamsq = gam * gam
	for d1 != 0 && (d1 <= 1/gamsq || d1 >= gamsq) {
		if d1 <= 1/gamsq {
			d1 *= gamsq
			x1 /= gam
			h.H11 /= gam
			h.H12 /= gam
		} else {
			d1 /= gamsq
			x1 *= gam
			h.H11 *= gam
			h.H12 *= gam
		}
	}
	for d2 != 0 && (math.Abs(d2) <= 1/gamsq || math.Abs(d2) >= gamsq) {
		if math.Abs(d2) <= 1/gamsq {
			d2 *= gamsq
			h.H21 /= gam
			h.H22 /= gam
		} else {
			d2 /= gamsq
			h.H21 *= gam
			h.H22 *= gam
		}
	}
	if !finite(x1) || !finite(h.H11) || !finite(h.H12) || !finite(h.H21) || !finite(h.H22) {
		return 0, 0, 0, ModifiedRotation{}, ErrRotation
	}
	return d1, d2, x1, h, nil
}

// ScaleReal implements real coefficient scaling, including CSSCAL/ZDSCAL.
// Unlike complex multiplication, it scales each component independently.
func (o Operations[T]) ScaleReal(ctx context.Context, e *compute.Execution, x view.Vector[T], a float64) error {
	if !view.DTypeOf[T]().IsComplex() {
		return o.Scale(ctx, e, x, blasReal[T](a))
	}
	if err := validate(ctx, e, true, x); err != nil {
		return err
	}
	_, err := execute(ctx, e, o.RealScaleOp, func(c context.Context, k compute.KernelContext, f RealScaleKernel[T]) (struct{}, error) {
		return struct{}{}, f(c, k, x, a)
	}, x)
	return err
}
func (o Operations[T]) ScaleRealAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], a float64) error {
	if !view.DTypeOf[T]().IsComplex() {
		return o.ScaleAsync(ctx, s, x, blasReal[T](a))
	}
	return submit(ctx, s, o.RealScaleAsyncOp, func(c context.Context, k compute.KernelContext, f RealScaleKernel[T]) error { return f(c, k, x, a) }, x)
}

// DSDOTAsync writes a double-precision dot product into a resident scalar.
func (o Operations[T]) DSDOTAsync(ctx context.Context, s *compute.Stream, x, y view.Vector[T], out view.Vector[float64]) error {
	e := s.Execution()
	if err := validate(ctx, e, false, x, y); err != nil {
		return err
	}
	if err := validateScalar(e, out); err != nil {
		return err
	}
	if out.Region().Overlaps(x.Region()) || out.Region().Overlaps(y.Region()) {
		return ErrAliasing
	}
	return submitScalar(ctx, s, o.DSDOTAsyncOp, func(c context.Context, k compute.KernelContext, f DSDOTIntoKernel[T]) error {
		return f(c, k, x, y, out)
	}, vectorOperand(x), vectorOperand(y), vectorOperand(out))
}

// SDSDOTAsync combines double-precision accumulation and bias before narrowing.
func (o Operations[T]) SDSDOTAsync(ctx context.Context, s *compute.Stream, x, y view.Vector[T], out view.Vector[float32], bias float32) error {
	e := s.Execution()
	if err := validate(ctx, e, false, x, y); err != nil {
		return err
	}
	if err := validateScalar(e, out); err != nil {
		return err
	}
	return submitScalar(ctx, s, o.SDSDOTAsyncOp, func(c context.Context, k compute.KernelContext, f SDSDOTIntoKernel[T]) error {
		return f(c, k, x, y, out, bias)
	}, vectorOperand(x), vectorOperand(y), vectorOperand(out))
}
