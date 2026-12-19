package reduction

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

var ErrTolerance = errors.New("compute/reduction: relative tolerance must be finite and nonnegative")

type AllFiniteKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T]) (bool, error)
type AllFiniteIntoKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[int64], view.Vector[T]) error
type WeightedErrorKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[T], view.Vector[T], float64) (float64, error)
type WeightedErrorIntoKernel[T vector.Number] func(context.Context, compute.KernelContext, view.Vector[float64], view.Vector[T], view.Vector[T], view.Vector[T], view.Vector[T], float64) error

func meta[T view.Scalar](v view.Vector[T]) dispatch.VectorOperand {
	return dispatch.VectorOperand{DType: view.DTypeOf[T](), Length: v.Len(), Stride: v.Stride()}
}
func live[T view.Scalar](c context.Context, e *compute.Execution, x view.Vector[T]) error {
	if c == nil {
		return compute.ErrInvalidContext
	}
	if err := c.Err(); err != nil {
		return err
	}
	if e == nil || e.Device() == nil {
		return compute.ErrInvalidExecution
	}
	return x.ValidateFor(e)
}

// AllFinite tests every component of x, including both parts of complex
// values. An empty vector is finite. Only a Boolean reaches the host.
func (o Core[T]) AllFinite(c context.Context, e *compute.Execution, x view.Vector[T]) (bool, error) {
	if err := live(c, e, x); err != nil {
		return false, err
	}
	f, err := compute.ResolveVector(e, o.AllFiniteOp, meta(x))
	if err != nil {
		return false, err
	}
	var v bool
	err = e.Run(c, func(c context.Context, k compute.KernelContext) error { var err error; v, err = f(c, k, x); return err })
	if err != nil {
		return false, err
	}
	return v, nil
}
func (o Core[T]) finiteInto(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[int64], x view.Vector[T]) error {
	if err := live(c, e, x); err != nil {
		return err
	}
	if err := d.ValidateFor(e); err != nil {
		return err
	}
	if err := result(d, x); err != nil {
		return err
	}
	op := o.AllFiniteIntoOp
	if s != nil {
		op = o.AllFiniteAsyncOp
	}
	f, err := compute.ResolveVector(e, op, meta(x), meta(d))
	if err != nil {
		return err
	}
	fn := func(c context.Context, k compute.KernelContext) error { return f(c, k, d, x) }
	if s != nil {
		return s.Submit(c, fn)
	}
	return e.Run(c, fn)
}

// AllFiniteInto writes a resident int64 predicate (1=finite, 0=nonfinite).
func (o Core[T]) AllFiniteInto(c context.Context, e *compute.Execution, d view.Vector[int64], x view.Vector[T]) error {
	return o.finiteInto(c, e, nil, d, x)
}
func (o Core[T]) AllFiniteAsync(c context.Context, s *compute.Stream, d view.Vector[int64], x view.Vector[T]) error {
	return o.finiteInto(c, s.Execution(), s, d, x)
}

func weightedValidate[T vector.Number](c context.Context, e *compute.Execution, a, b, res, atol view.Vector[T], rtol float64) error {
	if !ordered[T]() {
		return ErrUnordered
	}
	if !(rtol >= 0) || math.IsInf(rtol, 0) {
		return ErrTolerance
	}
	if err := live(c, e, a); err != nil {
		return err
	}
	for _, v := range [...]view.Vector[T]{b, res, atol} {
		if err := v.ValidateFor(e); err != nil {
			return err
		}
		if a.Len() != v.Len() {
			return vector.ErrLengthMismatch
		}
	}
	return nil
}

// SupportsWeightedErrorNorm checks whether the synchronous weighted norm
// has a compatible registered kernel for these views, including the execution's
// deterministic policy. It validates the same operands and tolerance as
// WeightedErrorNorm but does not execute a kernel or read any data. A missing
// kernel returns (false, nil); invalid input or other resolution errors are
// returned unchanged. Support is not a guarantee of successful execution.
func (o Core[T]) SupportsWeightedErrorNorm(c context.Context, e *compute.Execution, a, b, res, atol view.Vector[T], rtol float64) (bool, error) {
	if err := weightedValidate(c, e, a, b, res, atol, rtol); err != nil {
		return false, err
	}
	_, err := compute.ResolveVector(e, o.WeightedErrorOp, meta(a), meta(b), meta(res), meta(atol))
	if errors.Is(err, compute.ErrUnsupportedKernel) {
		return false, nil
	}
	return err == nil, err
}

// WeightedErrorNorm returns max(abs(res)/(atol+rtol*max(abs(a),abs(b)))).
// Real inputs only; invalid/nonfinite data or an undefined ratio produce
// +Inf, and an empty input produces zero. Overflowed positive denominators
// are clamped at MaxFloat64. No intermediate vectors are materialized.
func (o Core[T]) WeightedErrorNorm(c context.Context, e *compute.Execution, a, b, res, atol view.Vector[T], rtol float64) (float64, error) {
	if err := weightedValidate(c, e, a, b, res, atol, rtol); err != nil {
		return 0, err
	}
	f, err := compute.ResolveVector(e, o.WeightedErrorOp, meta(a), meta(b), meta(res), meta(atol))
	if err != nil {
		return 0, err
	}
	var v float64
	err = e.Run(c, func(c context.Context, k compute.KernelContext) error {
		var err error
		v, err = f(c, k, a, b, res, atol, rtol)
		return err
	})
	if err != nil {
		return 0, err
	}
	return v, nil
}
func (o Core[T]) weightedInto(c context.Context, e *compute.Execution, s *compute.Stream, d view.Vector[float64], a, b, res, atol view.Vector[T], rtol float64) error {
	if err := weightedValidate(c, e, a, b, res, atol, rtol); err != nil {
		return err
	}
	if err := d.ValidateFor(e); err != nil {
		return err
	}
	for _, v := range [...]view.Vector[T]{a, b, res, atol} {
		if err := result(d, v); err != nil {
			return err
		}
	}
	op := o.WeightedErrorIntoOp
	if s != nil {
		op = o.WeightedErrorAsyncOp
	}
	f, err := compute.ResolveVector(e, op, meta(a), meta(b), meta(res), meta(atol), meta(d))
	if err != nil {
		return err
	}
	fn := func(c context.Context, k compute.KernelContext) error { return f(c, k, d, a, b, res, atol, rtol) }
	if s != nil {
		return s.Submit(c, fn)
	}
	return e.Run(c, fn)
}

// WeightedErrorNormInto writes the weighted norm to a resident result.
func (o Core[T]) WeightedErrorNormInto(c context.Context, e *compute.Execution, d view.Vector[float64], a, b, res, atol view.Vector[T], rtol float64) error {
	return o.weightedInto(c, e, nil, d, a, b, res, atol, rtol)
}
func (o Core[T]) WeightedErrorNormAsync(c context.Context, s *compute.Stream, d view.Vector[float64], a, b, res, atol view.Vector[T], rtol float64) error {
	return o.weightedInto(c, s.Execution(), s, d, a, b, res, atol, rtol)
}

// PreparedAllFinite caches the host-result predicate kernel and immutable view.
type PreparedAllFinite[T vector.Number] struct {
	e *compute.Execution
	x view.Vector[T]
	f AllFiniteKernel[T]
}

func (o Core[T]) PrepareAllFinite(c context.Context, e *compute.Execution, x view.Vector[T]) (*PreparedAllFinite[T], error) {
	if err := live(c, e, x); err != nil {
		return nil, err
	}
	f, err := compute.ResolveVector(e, o.AllFiniteOp, meta(x))
	if err != nil {
		return nil, err
	}
	return &PreparedAllFinite[T]{e, x, f}, nil
}
func (p *PreparedAllFinite[T]) Run(c context.Context) (bool, error) {
	if p == nil || p.e == nil {
		return false, compute.ErrInvalidExecution
	}
	if err := live(c, p.e, p.x); err != nil {
		return false, err
	}
	var v bool
	err := p.e.Run(c, func(c context.Context, k compute.KernelContext) error {
		var err error
		v, err = p.f(c, k, p.x)
		return err
	})
	if err != nil {
		return false, err
	}
	return v, nil
}
