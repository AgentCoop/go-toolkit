package vector

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/view"
)

// RotationGeneratorKernel generates packed resident Givens parameters.
type RotationGeneratorKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T]) error

// ResidentRotationKernel applies coefficients read from device-resident storage.
type ResidentRotationKernel[T Number] func(context.Context, compute.KernelContext, view.Vector[T], view.Vector[T], view.Vector[T]) error

func (o Operations[T]) generateRotation(ctx context.Context, e *compute.Execution, s *compute.Stream, out, in view.Vector[T], modified bool) error {
	if err := execop.Validate(ctx, e, in, out); err != nil {
		return err
	}
	n, m := 2, 4
	p := o.ROTGIntoOp
	if modified {
		if view.DTypeOf[T]().IsComplex() {
			return ErrRotation
		}
		n, m = 4, 7
		p = o.ROTMGIntoOp
	}
	if in.Len() != n || out.Len() != m {
		return ErrLengthMismatch
	}
	if out.MaySelfOverlap() {
		return ErrOverlappingOutput
	}
	if out.Alias(in) != view.Disjoint {
		return ErrAliasing
	}
	return execop.Invoke(ctx, e, s, p, func(c context.Context, k compute.KernelContext, f RotationGeneratorKernel[T]) error {
		return f(c, k, out, in)
	}, in, out)
}
func (o Operations[T]) rotateResident(ctx context.Context, e *compute.Execution, s *compute.Stream, x, y, p view.Vector[T], modified bool) error {
	if err := validate(ctx, e, true, x, y); err != nil {
		return err
	}
	if err := p.ValidateFor(e); err != nil {
		return err
	}
	n := 4
	op := o.ROTFromOp
	if modified {
		if view.DTypeOf[T]().IsComplex() {
			return ErrRotation
		}
		n = 7
		op = o.ROTMFromOp
	}
	if p.Len() != n {
		return ErrLengthMismatch
	}
	if y.MaySelfOverlap() {
		return ErrOverlappingOutput
	}
	if x.Alias(y) != view.Disjoint || x.Alias(p) != view.Disjoint || y.Alias(p) != view.Disjoint {
		return ErrAliasing
	}
	return execop.Invoke(ctx, e, s, op, func(c context.Context, k compute.KernelContext, f ResidentRotationKernel[T]) error {
		return f(c, k, x, y, p)
	}, x, y, p)
}

// ROTGInto generates [c,s,r,z] from [a,b]. C is stored with zero imaginary
// part, and z is zero for complex types. The input is not modified.
func (o Operations[T]) ROTGInto(ctx context.Context, e *compute.Execution, out, in view.Vector[T]) error {
	return o.generateRotation(ctx, e, nil, out, in, false)
}
func (o Operations[T]) ROTGIntoAsync(ctx context.Context, s *compute.Stream, out, in view.Vector[T]) error {
	return o.generateRotation(ctx, s.Execution(), s, out, in, false)
}

// ROTMGInto generates [d1',d2',x1',h11,h12,h21,h22] from [d1,d2,x1,y1].
// Only real dtypes are supported. Coefficients are fully expanded.
func (o Operations[T]) ROTMGInto(ctx context.Context, e *compute.Execution, out, in view.Vector[T]) error {
	return o.generateRotation(ctx, e, nil, out, in, true)
}
func (o Operations[T]) ROTMGIntoAsync(ctx context.Context, s *compute.Stream, out, in view.Vector[T]) error {
	return o.generateRotation(ctx, s.Execution(), s, out, in, true)
}

// ROTFrom applies c and s from a resident ROTGInto result.
func (o Operations[T]) ROTFrom(ctx context.Context, e *compute.Execution, x, y, p view.Vector[T]) error {
	return o.rotateResident(ctx, e, nil, x, y, p, false)
}
func (o Operations[T]) ROTFromAsync(ctx context.Context, s *compute.Stream, x, y, p view.Vector[T]) error {
	return o.rotateResident(ctx, s.Execution(), s, x, y, p, false)
}

// ROTMFrom applies the four coefficients from a resident ROTMGInto result.
func (o Operations[T]) ROTMFrom(ctx context.Context, e *compute.Execution, x, y, p view.Vector[T]) error {
	return o.rotateResident(ctx, e, nil, x, y, p, true)
}
func (o Operations[T]) ROTMFromAsync(ctx context.Context, s *compute.Stream, x, y, p view.Vector[T]) error {
	return o.rotateResident(ctx, s.Execution(), s, x, y, p, true)
}
