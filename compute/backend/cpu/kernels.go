package cpu

import (
	"context"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Kernels returns an explicit portable-Go kernel provider. It does not open
// devices or mutate a global registry. Large elementwise operations use the
// available Go scheduler parallelism. Register it with Options.WithKernels.
func Kernels() backend.KernelProviderFunc { return KernelsWithWorkers(0) }

// KernelsWithWorkers caps the number of workers per elementwise operation.
// Zero selects runtime.GOMAXPROCS(0) dynamically; one forces serial execution.
// Small vectors and reductions remain serial. Negative limits are invalid.
func KernelsWithWorkers(workers int) backend.KernelProviderFunc {
	return func(r *dispatch.Registry) error {
		if workers < 0 {
			return fmt.Errorf("cpu: negative worker limit %d", workers)
		}
		if err := registerVector(r, vector.Float64(), workers); err != nil {
			return err
		}
		if err := registerVector(r, vector.Complex128(), workers); err != nil {
			return err
		}
		if err := registerVector(r, vector.Float32(), workers); err != nil {
			return err
		}
		return registerVector(r, vector.Complex64(), workers)
	}
}

func registerVector[T vector.Number](r *dispatch.Registry, o vector.Operations[T], workers int) error {
	key := dispatch.Key{Device: device.KindCPU, DType: view.DTypeOf[T](), Layout: descriptor.Strided}
	axpyFn := vector.AXPYKernel[T](func(ctx context.Context, call compute.KernelContext, y, x view.Vector[T], alpha T) error {
		return axpy(ctx, call, y, x, alpha, workers)
	})
	for _, op := range []dispatch.Operation[vector.AXPYKernel[T]]{o.AXPYOp, o.AXPYAsyncOp} {
		if err := register(r, op, key, axpyFn); err != nil {
			return err
		}
	}
	scaleFn := vector.ScaleKernel[T](func(ctx context.Context, call compute.KernelContext, x view.Vector[T], alpha T) error {
		return scale(ctx, call, x, alpha, workers)
	})
	for _, op := range []dispatch.Operation[vector.ScaleKernel[T]]{o.ScaleOp, o.ScaleAsyncOp} {
		if err := register(r, op, key, scaleFn); err != nil {
			return err
		}
	}
	copyFn := vector.CopyKernel[T](func(ctx context.Context, call compute.KernelContext, dst, src view.Vector[T]) error {
		return copyVector(ctx, call, dst, src, workers)
	})
	for _, op := range []dispatch.Operation[vector.CopyKernel[T]]{o.CopyOp, o.CopyAsyncOp} {
		if err := register(r, op, key, copyFn); err != nil {
			return err
		}
	}
	if err := register(r, o.DotOp, key, dotKernel[T](false)); err != nil {
		return err
	}
	if err := register(r, o.DotConjOp, key, dotKernel[T](true)); err != nil {
		return err
	}
	if err := register(r, o.Norm1Op, key, normKernel[T](norm1)); err != nil {
		return err
	}
	if err := register(r, o.Norm2Op, key, normKernel[T](norm2)); err != nil {
		return err
	}
	if err := register(r, o.NormInfOp, key, normKernel[T](normInf)); err != nil {
		return err
	}
	return registerScalarAsync(r, o, key, workers)
}

func register[F any](r *dispatch.Registry, op dispatch.Operation[F], key dispatch.Key, fn F) error {
	return dispatch.Register(r, op, key, dispatch.Candidate[F]{
		ID: "go", Driver: driver, Priority: 0, Deterministic: true, Kernel: fn,
	})
}
