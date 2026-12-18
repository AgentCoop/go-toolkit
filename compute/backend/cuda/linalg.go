package cuda

import (
	"context"
	"errors"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/view"
)

type nativeOperand interface {
	Buffer() *compute.Buffer
	Offset() int
}

func runDense[T realNumber](ctx context.Context, k compute.KernelContext, name string, dst, first, second nativeOperand, args launchArgs, structure ...nativeOperand) error {
	d, ok := k.Device().(*Device)
	if !ok {
		return backend.ErrUnsupportedCapability
	}
	var bufs [5]*buffer
	operands := append([]nativeOperand{dst, first, second}, structure...)
	for i, v := range operands {
		raw, err := k.Buffer(v.Buffer())
		if err != nil {
			return err
		}
		b, ok := raw.(*buffer)
		if !ok || b.dev != d {
			return memory.ErrInvalidBuffer
		}
		bufs[i] = b
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return memory.ErrClosed
	}
	for i := range operands {
		if bufs[i].closed {
			return memory.ErrClosed
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if args.n == 0 {
		return nil
	}
	size := view.DTypeOf[T]().Size()
	args.f32 = size == 4
	args.y = bufs[0].ptr + uint64(dst.Offset()*size)
	args.x = bufs[1].ptr + uint64(first.Offset()*size)
	args.aux = bufs[2].ptr + uint64(second.Offset()*size)
	if len(structure) == 2 {
		args.offsets = bufs[3].ptr + uint64(structure[0].Offset()*4)
		args.indices = bufs[4].ptr + uint64(structure[1].Offset()*4)
	}
	if err := d.loadModuleLocked(&d.vectorModule, portableVector); err != nil {
		return err
	}
	if native := k.NativeStream(); native != nil {
		s, ok := native.(*nativeStream)
		if !ok || s.dev != d {
			return backend.ErrUnsupportedCapability
		}
		args.stream = s.handle
	} else {
		q, err := d.synchronousQueueLocked()
		if err != nil {
			return err
		}
		args.stream = q
	}
	err := d.launchLocked(&d.vectorModule, name, args)
	if k.NativeStream() == nil {
		return errors.Join(err, d.waitQueueLocked(args.stream))
	}
	return err
}

func registerLinalg[T realNumber](r *dispatch.Registry, o linalg.Operations[T], key dispatch.Key, suffix string) error {
	gemv := linalg.GEMVKernel[T](func(c context.Context, k compute.KernelContext, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T) error {
		return runDense[T](c, k, "gemv_"+suffix, y, x, a, launchArgs{n: y.Len(), ys: y.Stride(), xs: x.Stride(), alpha: float64(alpha), beta: float64(beta), cols: a.Cols(), rs: a.RowStride(), cs: a.ColStride()})
	})
	for _, op := range []dispatch.Operation[linalg.GEMVKernel[T]]{o.GEMVOp, o.GEMVAsyncOp} {
		if err := register(r, op, key, gemv); err != nil {
			return err
		}
	}
	gemm := linalg.GEMMKernel[T](func(c context.Context, k compute.KernelContext, out, a, b view.Matrix[T], alpha, beta T) error {
		return runDense[T](c, k, "gemm_"+suffix, out, a, b, launchArgs{n: out.NumElements(), ys: out.RowStride(), cs: out.ColStride(), xs: a.RowStride(), rs: a.ColStride(), br: b.RowStride(), bc: b.ColStride(), cols: out.Cols(), inner: a.Cols(), alpha: float64(alpha), beta: float64(beta)})
	})
	for _, op := range []dispatch.Operation[linalg.GEMMKernel[T]]{o.GEMMOp, o.GEMMAsyncOp} {
		if err := register(r, op, key, gemm); err != nil {
			return err
		}
	}
	ger := linalg.GERKernel[T](func(c context.Context, k compute.KernelContext, a view.Matrix[T], x, y view.Vector[T], alpha T) error {
		return runDense[T](c, k, "ger_"+suffix, a, x, y, launchArgs{n: a.NumElements(), ys: a.RowStride(), cs: a.ColStride(), xs: x.Stride(), rs: y.Stride(), cols: a.Cols(), alpha: float64(alpha)})
	})
	for _, op := range []dispatch.Operation[linalg.GERKernel[T]]{o.GEROp, o.GERAsyncOp} {
		if err := register(r, op, key, ger); err != nil {
			return err
		}
	}
	return registerTriangular(r, o, key, suffix)
}
