package cuda

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func registerBasicElementwise[T vector.Number](r *dispatch.Registry, o elementwise.BasicOperations[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	a := elementwise.ArithmeticKernel[T](func(c context.Context, k compute.KernelContext, d, x, y view.Vector[T], op elementwise.Arithmetic) error {
		return runNumerical(c, k, "ew_arith_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), rs: y.Stride(), inner: int(op)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(y, auxSlot))
	})
	if err := numericPair(r, key, o.ArithmeticOp.Sync, o.ArithmeticOp.Async, a); err != nil {
		return err
	}
	u := elementwise.NumericUnaryKernel[T](func(c context.Context, k compute.KernelContext, d, x view.Vector[T], op elementwise.NumericUnary) error {
		return runNumerical(c, k, "ew_unary_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), inner: int(op)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
	})
	if err := numericPair(r, key, o.UnaryOp.Sync, o.UnaryOp.Async, u); err != nil {
		return err
	}
	p := elementwise.PredicateKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[int32], x view.Vector[T], op elementwise.Predicate) error {
		return runNumerical(c, k, "ew_pred_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), inner: int(op)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
	})
	if err := numericPair(r, key, o.PredicateOp.Sync, o.PredicateOp.Async, p); err != nil {
		return err
	}
	eq := elementwise.EqualityKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[int32], x, y view.Vector[T], not bool) error {
		v := 0
		if not {
			v = 1
		}
		return runNumerical(c, k, "ew_eq_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), rs: y.Stride(), inner: v}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(y, auxSlot))
	})
	if err := numericPair(r, key, o.EqualOp.Sync, o.EqualOp.Async, eq); err != nil {
		return err
	}
	sel := elementwise.WhereKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[T], m view.Vector[int32], x, y view.Vector[T]) error {
		return runNumerical(c, k, "ew_where_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), rs: y.Stride(), cs: m.Stride()}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(y, auxSlot), bindNumeric(m, indexSlot))
	})
	if err := numericPair(r, key, o.WhereOp.Sync, o.WhereOp.Async, sel); err != nil {
		return err
	}
	comp := elementwise.ComponentKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[float64], x view.Vector[T], kind elementwise.Component) error {
		return runNumerical(c, k, "ew_component_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), inner: int(kind)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
	})
	return numericPair(r, key, o.ComponentOp.Sync, o.ComponentOp.Async, comp)
}
func registerExtendedReal[T realNumber](r *dispatch.Registry, o elementwise.ExtendedReal[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	u := elementwise.RealUnaryKernel[T](func(c context.Context, k compute.KernelContext, d, x view.Vector[T], op elementwise.RealUnary) error {
		return runNumerical(c, k, "ew_real_unary_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), inner: int(op)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
	})
	if err := numericPair(r, key, o.RealUnaryOp.Sync, o.RealUnaryOp.Async, u); err != nil {
		return err
	}
	b := elementwise.RealBinaryKernel[T](func(c context.Context, k compute.KernelContext, d, x, y view.Vector[T], op elementwise.RealBinary) error {
		return runNumerical(c, k, "ew_real_binary_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), rs: y.Stride(), inner: int(op)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(y, auxSlot))
	})
	if err := numericPair(r, key, o.RealBinaryOp.Sync, o.RealBinaryOp.Async, b); err != nil {
		return err
	}
	cmp := elementwise.CompareKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[int32], x, y view.Vector[T], op elementwise.Compare) error {
		return runNumerical(c, k, "ew_compare_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), rs: y.Stride(), inner: int(op)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(y, auxSlot))
	})
	return numericPair(r, key, o.CompareOp.Sync, o.CompareOp.Async, cmp)
}

func registerMask(r *dispatch.Registry) error {
	o := elementwise.Mask()
	f := elementwise.MaskKernel(func(c context.Context, k compute.KernelContext, d, x, y view.Vector[int32], op elementwise.Logical) error {
		return runNumerical(c, k, "ew_mask_i32", launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), rs: y.Stride(), inner: int(op)}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(y, auxSlot))
	})
	return numericPair(r, numericKey[int32](descriptor.Strided), o.Op.Sync, o.Op.Async, f)
}
