package elementwise

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/view"
)

// Mask values use int32 storage: zero is false, any nonzero value is true.
// All logical operations produce canonical zero or one.
type Logical uint8

const (
	AndKind Logical = iota
	OrKind
	XorKind
	NotKind
)

type MaskKernel func(context.Context, compute.KernelContext, view.Vector[int32], view.Vector[int32], view.Vector[int32], Logical) error
type MaskOperations struct{ Op execop.Pair[MaskKernel] }

var maskOps = MaskOperations{execop.DefinePair[MaskKernel]("elementwise.mask", "i32")}

func Mask() MaskOperations { return maskOps }
func (o MaskOperations) run(c context.Context, e *compute.Execution, s *compute.Stream, d, x, y view.Vector[int32], op Logical) error {
	if err := valueOutput(d, x, y); err != nil {
		return err
	}
	return execop.Invoke(c, e, s, o.Op, func(c context.Context, k compute.KernelContext, f MaskKernel) error { return f(c, k, d, x, y, op) }, d, x, y)
}

// And computes a logical mask; exact in-place alias is allowed.
func (o MaskOperations) And(c context.Context, e *compute.Execution, d, x, y view.Vector[int32]) error {
	return o.run(c, e, nil, d, x, y, AndKind)
}
func (o MaskOperations) AndAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[int32]) error {
	return o.run(c, s.Execution(), s, d, x, y, AndKind)
}

// Or computes a logical mask; exact in-place alias is allowed.
func (o MaskOperations) Or(c context.Context, e *compute.Execution, d, x, y view.Vector[int32]) error {
	return o.run(c, e, nil, d, x, y, OrKind)
}
func (o MaskOperations) OrAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[int32]) error {
	return o.run(c, s.Execution(), s, d, x, y, OrKind)
}

// Xor computes a logical mask; exact in-place alias is allowed.
func (o MaskOperations) Xor(c context.Context, e *compute.Execution, d, x, y view.Vector[int32]) error {
	return o.run(c, e, nil, d, x, y, XorKind)
}
func (o MaskOperations) XorAsync(c context.Context, s *compute.Stream, d, x, y view.Vector[int32]) error {
	return o.run(c, s.Execution(), s, d, x, y, XorKind)
}

// Not computes a logical mask; exact in-place alias is allowed.
func (o MaskOperations) Not(c context.Context, e *compute.Execution, d, x view.Vector[int32]) error {
	return o.run(c, e, nil, d, x, x, NotKind)
}
func (o MaskOperations) NotAsync(c context.Context, s *compute.Stream, d, x view.Vector[int32]) error {
	return o.run(c, s.Execution(), s, d, x, x, NotKind)
}
