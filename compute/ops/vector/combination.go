package vector

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
	"slices"
)

// MaxCombinationTerms bounds a single fused invocation on every backend.
const MaxCombinationTerms = 8

var ErrCombinationTerms = errors.New("compute/vector: invalid linear combination term count")

type CombinationKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], []view.Vector[T], []T) error

func combinationValidate[T Number](ctx context.Context, e *compute.Execution, dst view.Vector[T], xs []view.Vector[T]) error {
	if len(xs) > MaxCombinationTerms {
		return ErrCombinationTerms
	}
	return validate(ctx, e, true, dst, xs...)
}
func resolveCombination[T Number](e *compute.Execution, op dispatch.Operation[CombinationKernel[T]], dst view.Vector[T], xs []view.Vector[T]) (CombinationKernel[T], error) {
	var metadata [MaxCombinationTerms + 1]dispatch.VectorOperand
	metadata[0] = vectorOperand(dst)
	for i, x := range xs {
		metadata[i+1] = vectorOperand(x)
	}
	return compute.ResolveVector(e, op, metadata[:len(xs)+1]...)
}

// LinearCombination assigns dst = sum(coeffs[j]*xs[j]) in the specified
// term order. Zero coefficients do not read their inputs, and zero terms
// fill dst with zero. Exact aliasing is safe; partial aliasing is rejected.
func (o Operations[T]) LinearCombination(ctx context.Context, e *compute.Execution, dst view.Vector[T], xs []view.Vector[T], coeffs []T) error {
	if len(xs) != len(coeffs) {
		return ErrCombinationTerms
	}
	if err := combinationValidate(ctx, e, dst, xs); err != nil {
		return err
	}
	f, err := resolveCombination(e, o.LinearCombinationOp, dst, xs)
	if err != nil {
		return err
	}
	return e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, dst, xs, coeffs) })
}

// LinearCombinationAsync snapshots the input bindings and coefficients before
// admission. The underlying data must remain live until stream completion.
func (o Operations[T]) LinearCombinationAsync(ctx context.Context, s *compute.Stream, dst view.Vector[T], xs []view.Vector[T], coeffs []T) error {
	if len(xs) != len(coeffs) {
		return ErrCombinationTerms
	}
	e := s.Execution()
	if err := combinationValidate(ctx, e, dst, xs); err != nil {
		return err
	}
	f, err := resolveCombination(e, o.LinearCombinationAsyncOp, dst, xs)
	if err != nil {
		return err
	}
	xs = slices.Clone(xs)
	coeffs = slices.Clone(coeffs)
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, dst, xs, coeffs) })
}

// PreparedCombination binds the immutable input and output views and selected
// kernels. The coefficients can change on each invocation.
type PreparedCombination[T Number] struct {
	e           *compute.Execution
	dst         view.Vector[T]
	xs          []view.Vector[T]
	sync, async CombinationKernel[T]
}

func (o Operations[T]) PrepareLinearCombination(ctx context.Context, e *compute.Execution, dst view.Vector[T], xs []view.Vector[T]) (*PreparedCombination[T], error) {
	if err := combinationValidate(ctx, e, dst, xs); err != nil {
		return nil, err
	}
	f, err := resolveCombination(e, o.LinearCombinationOp, dst, xs)
	if err != nil {
		return nil, err
	}
	g, _ := resolveCombination(e, o.LinearCombinationAsyncOp, dst, xs)
	return &PreparedCombination[T]{e, dst, slices.Clone(xs), f, g}, nil
}
func (p *PreparedCombination[T]) Run(ctx context.Context, coeffs []T) error {
	if p == nil || p.e == nil {
		return compute.ErrInvalidExecution
	}
	if len(coeffs) != len(p.xs) {
		return ErrCombinationTerms
	}
	if err := validatePrepared(ctx, p.e, p.dst, p.xs...); err != nil {
		return err
	}
	return p.e.Run(ctx, func(c context.Context, k compute.KernelContext) error { return p.sync(c, k, p.dst, p.xs, coeffs) })
}
func (p *PreparedCombination[T]) Submit(ctx context.Context, s *compute.Stream, coeffs []T) error {
	if p == nil || !preparedStream(p.e, s) {
		return compute.ErrInvalidExecution
	}
	if len(coeffs) != len(p.xs) {
		return ErrCombinationTerms
	}
	if p.async == nil {
		return dispatch.ErrUnsupportedKernel
	}
	if err := validatePrepared(ctx, p.e, p.dst, p.xs...); err != nil {
		return err
	}
	coeffs = slices.Clone(coeffs)
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return p.async(c, k, p.dst, p.xs, coeffs) })
}

// CheckedCombinationKernel is a combination that clears a resident int64
// predicate when any output element is nonfinite. It never sets the predicate.
type CheckedCombinationKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[int64], view.Vector[T], []view.Vector[T], []T) error

// LinearCombinationCheckedAsync performs LinearCombination and clears valid
// to zero if any output is nonfinite. Initialize valid to one before the first
// submission; its value is sticky until reset by the caller. The predicate
// must be a nonaliasing, resident one-element vector on the stream device.
func (o Operations[T]) LinearCombinationCheckedAsync(ctx context.Context, s *compute.Stream, valid view.Vector[int64], dst view.Vector[T], xs []view.Vector[T], coeffs []T) error {
	if len(xs) != len(coeffs) {
		return ErrCombinationTerms
	}
	e := s.Execution()
	if err := combinationValidate(ctx, e, dst, xs); err != nil {
		return err
	}
	if err := valid.ValidateFor(e); err != nil {
		return err
	}
	if valid.Len() != 1 {
		return ErrLengthMismatch
	}
	if valid.Region().Overlaps(dst.Region()) {
		return ErrAliasing
	}
	var metadata [MaxCombinationTerms + 2]dispatch.VectorOperand
	metadata[0] = vectorOperand(dst)
	for i, x := range xs {
		if valid.Region().Overlaps(x.Region()) {
			return ErrAliasing
		}
		metadata[i+1] = vectorOperand(x)
	}
	metadata[len(xs)+1] = dispatch.VectorOperand{DType: view.DTypeOf[int64](), Length: 1, Stride: valid.Stride()}
	f, err := compute.ResolveVector(e, o.LinearCombinationCheckedAsyncOp, metadata[:len(xs)+2]...)
	if err != nil {
		return err
	}
	xs, coeffs = slices.Clone(xs), slices.Clone(coeffs)
	return s.Submit(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, valid, dst, xs, coeffs) })
}
