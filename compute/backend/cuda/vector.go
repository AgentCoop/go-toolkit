package cuda

import (
	"context"
	_ "embed"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

//go:generate python3 kernels/generate.py
//go:generate ptxas -arch=sm_61 -O3 kernels/vector.ptx -o kernels/vector.sm61.cubin
//go:embed kernels/vector.sm61.cubin
var vectorImage []byte

type realNumber interface{ float32 | float64 }

// Kernels registers the initial Pascal (SM 6.1) real vector write kernels.
// Other devices or operators resolve normally to ErrUnsupportedKernel.
func Kernels() backend.KernelProviderFunc {
	return func(r *dispatch.Registry) error {
		if err := registerVector(r, vector.Float32(), "f32"); err != nil {
			return err
		}
		return registerVector(r, vector.Float64(), "f64")
	}
}
func registerVector[T realNumber](r *dispatch.Registry, o vector.Operations[T], suffix string) error {
	key := dispatch.Key{Device: device.KindCUDA, DType: view.DTypeOf[T](), Layout: descriptor.Strided}
	if err := register(r, o.AXPYOp, key, vector.AXPYKernel[T](func(ctx context.Context, k compute.KernelContext, y, x view.Vector[T], alpha T) error {
		return runVector(ctx, k, "axpy_"+suffix, y, x, alpha)
	})); err != nil {
		return err
	}
	if err := register(r, o.ScaleOp, key, vector.ScaleKernel[T](func(ctx context.Context, k compute.KernelContext, x view.Vector[T], alpha T) error {
		return runVector(ctx, k, "scale_"+suffix, x, x, alpha)
	})); err != nil {
		return err
	}
	return register(r, o.CopyOp, key, vector.CopyKernel[T](func(ctx context.Context, k compute.KernelContext, y, x view.Vector[T]) error {
		return runVector(ctx, k, "copy_"+suffix, y, x, 0)
	}))
}
func register[F any](r *dispatch.Registry, op dispatch.Operation[F], key dispatch.Key, fn F) error {
	return dispatch.Register(r, op, key, dispatch.Candidate[F]{ID: "cuda-sm61", Driver: driverName, Requires: []device.Feature{sm61}, Deterministic: true, Kernel: fn})
}

func runVector[T realNumber](ctx context.Context, k compute.KernelContext, name string, y, x view.Vector[T], alpha T) error {
	d, ok := k.Device().(*Device)
	if !ok {
		return backend.ErrUnsupportedCapability
	}
	// Borrow storage through the execution token; native state is rechecked
	// under the same lock used by allocation, transfers and early Close.
	yRaw, err := k.Buffer(y.Buffer())
	if err != nil {
		return err
	}
	xRaw, err := k.Buffer(x.Buffer())
	if err != nil {
		return err
	}
	yb, ok := yRaw.(*buffer)
	if !ok {
		return memory.ErrInvalidBuffer
	}
	xb, ok := xRaw.(*buffer)
	if !ok || yb.dev != d || xb.dev != d {
		return memory.ErrInvalidBuffer
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || yb.closed || xb.closed {
		return memory.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if y.Len() == 0 {
		return nil
	}
	if !d.info.HasFeature(sm61) {
		return fmt.Errorf("%w: SM 6.1 required", backend.ErrUnsupportedCapability)
	}
	if d.module == 0 {
		d.module, err = d.api.module(d.handle, vectorImage)
		if err != nil {
			d.module = 0
			return err
		}
	}
	size := view.DTypeOf[T]().Size()
	return d.api.launch(d.handle, d.module, name, launchArgs{
		n: y.Len(), ys: y.Stride(), xs: x.Stride(),
		y: yb.ptr + uint64(y.Offset()*size), x: xb.ptr + uint64(x.Offset()*size),
		alpha: float64(alpha), f32: size == 4,
	})
}
