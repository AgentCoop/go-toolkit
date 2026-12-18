package cpu

import (
	"go-toolkit/compute/backend"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Kernels returns an explicit portable-Go kernel provider. It does not open
// devices or mutate a global registry. Register it with Options.WithKernels.
func Kernels() backend.KernelProviderFunc {
	return func(r *dispatch.Registry) error {
		if err := registerVector(r, vector.Float64()); err != nil {
			return err
		}
		if err := registerVector(r, vector.Complex128()); err != nil {
			return err
		}
		if err := registerVector(r, vector.Float32()); err != nil {
			return err
		}
		return registerVector(r, vector.Complex64())
	}
}

func registerVector[T vector.Number](r *dispatch.Registry, o vector.Operations[T]) error {
	key := dispatch.Key{Device: device.KindCPU, DType: view.DTypeOf[T](), Layout: descriptor.Strided}
	if err := register(r, o.AXPYOp, key, vector.AXPYKernel[T](axpy[T])); err != nil {
		return err
	}
	if err := register(r, o.ScaleOp, key, vector.ScaleKernel[T](scale[T])); err != nil {
		return err
	}
	if err := register(r, o.CopyOp, key, vector.CopyKernel[T](copyVector[T])); err != nil {
		return err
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
	return register(r, o.NormInfOp, key, normKernel[T](normInf))
}

func register[F any](r *dispatch.Registry, op dispatch.Operation[F], key dispatch.Key, fn F) error {
	return dispatch.Register(r, op, key, dispatch.Candidate[F]{
		ID: "go", Driver: driver, Priority: 0, Deterministic: true, Kernel: fn,
	})
}
