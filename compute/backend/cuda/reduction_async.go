package cuda

import (
	"context"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func registerScalarReductions[T realNumber](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, suffix string) error {
	dot := vector.DotIntoKernel[T](func(c context.Context, k compute.KernelContext, x, y, out view.Vector[T]) error {
		return runReductionAsync(c, k, x, y, out, reduceDot, suffix)
	})
	if err := register(r, o.DotAsyncOp, key, dot); err != nil {
		return err
	}
	if err := register(r, o.DotConjAsyncOp, key, dot); err != nil {
		return err
	}
	norm := func(kind reductionKind) vector.NormIntoKernel[T] {
		return func(c context.Context, k compute.KernelContext, x view.Vector[T], out view.Vector[float64]) error {
			return runReductionAsync(c, k, x, x, out, kind, suffix)
		}
	}
	if err := register(r, o.Norm1AsyncOp, key, norm(reduceNorm1)); err != nil {
		return err
	}
	if err := register(r, o.Norm2AsyncOp, key, norm(reduceNorm2)); err != nil {
		return err
	}
	return register(r, o.NormInfAsyncOp, key, norm(reduceNormInf))
}

func runReductionAsync[T, R realNumber](ctx context.Context, k compute.KernelContext, x, y view.Vector[T], out view.Vector[R], kind reductionKind, suffix string) error {
	d, ok := k.Device().(*Device)
	if !ok {
		return backend.ErrUnsupportedCapability
	}
	s, ok := k.NativeStream().(*nativeStream)
	if !ok || s.dev != d {
		return backend.ErrUnsupportedCapability
	}
	rawX, err := k.Buffer(x.Buffer())
	if err != nil {
		return err
	}
	rawY, err := k.Buffer(y.Buffer())
	if err != nil {
		return err
	}
	rawOut, err := k.Buffer(out.Buffer())
	if err != nil {
		return err
	}
	xb, xOK := rawX.(*buffer)
	yb, yOK := rawY.(*buffer)
	ob, oOK := rawOut.(*buffer)
	if !xOK || !yOK || !oOK || xb.dev != d || yb.dev != d || ob.dev != d {
		return memory.ErrInvalidBuffer
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || xb.closed || yb.closed || ob.closed {
		return memory.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := d.loadModuleLocked(&d.reductionModule, warpReduction, portableReduction); err != nil {
		return err
	}
	// One workspace per stream. Reuse is safe because all passes of one
	// reduction precede all passes of the next reduction on that stream.
	if s.reductionWorkspace == 0 {
		ptr, err := d.api.alloc(d.handle, reductionWorkspaceBytes+8)
		if err != nil {
			return err
		}
		s.reductionWorkspace = ptr
	}
	size := view.DTypeOf[T]().Size()
	result := ob.ptr + uint64(out.Offset()*view.DTypeOf[R]().Size())
	a := reductionArgs{stream: s.handle, n: x.Len(), xs: x.Stride(), ys: y.Stride(), x: xb.ptr + uint64(x.Offset()*size), y: yb.ptr + uint64(y.Offset()*size)}
	switch kind {
	case reduceSum:
		return s.reduceInto("sum_"+suffix, "sum_"+suffix, a, result)
	case reduceDot:
		return s.reduceInto("dot_"+suffix, "sum_"+suffix, a, result)
	case reduceNorm1:
		return s.reduceInto("abs_sum_"+suffix, "sum_f64", a, result)
	case reduceNormInf:
		return s.reduceInto("abs_max_"+suffix, "abs_max_f64", a, result)
	case reduceNorm2:
		scale := s.reductionWorkspace + reductionResultOffset
		sum := scale + 8
		if err := s.reduceInto("abs_max_"+suffix, "abs_max_f64", a, scale); err != nil {
			return err
		}
		a.y = scale
		if err := s.reduceInto("scaled_square_device_"+suffix, "sum_f64", a, sum); err != nil {
			return err
		}
		final := reductionArgs{stream: s.handle, blocks: 1, x: scale, y: sum, out: result}
		return d.reduceKernelLocked(&d.reductionModule, "norm2_finalize", final)
	default:
		return backend.ErrUnsupportedCapability
	}
}
func (s *nativeStream) reduceInto(first, final string, a reductionArgs, result uint64) error {
	d := s.dev
	// For empty inputs, launch a single identity block without reading any
	// input address. All reduction operations then write a zero scalar.
	a.blocks = 1
	if a.n > 0 {
		a.blocks = min(1+(a.n-1)/reductionThreads, maxReductionBlocks)
	}
	a.out = result
	if a.blocks > 1 {
		a.out = s.reductionWorkspace
	}
	if err := d.reduceKernelLocked(&d.reductionModule, first, a); err != nil {
		return err
	}
	if a.blocks == 1 {
		return nil
	}
	merge := reductionArgs{stream: s.handle, n: a.blocks, xs: 1, x: s.reductionWorkspace, out: result, blocks: 1}
	return d.reduceKernelLocked(&d.reductionModule, final, merge)
}
