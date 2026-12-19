package cuda

import (
	"context"
	_ "embed"
	"errors"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

//go:embed kernels/modules/vector.ptx
var vectorSource string

// cuModuleLoadData requires NUL-terminated PTX. The driver JIT compiles it
// for the current CUDA context's actual GPU rather than a fixed architecture.
var vectorImage = []byte(vectorSource + "\x00")

// vectorPTX identifies devices meeting the minimum compute capability and
// driver API version of the embedded portable vector program (SM 5.0 / CUDA 9).
// The driver still has to successfully JIT-compile the program.
const vectorPTX device.Feature = "cuda.vector_ptx"
const minVectorComputeMajor = 5
const minPortableDriverAPI = 9000

var portableVector = ptxVariant{
	id: "vector-ptx60", image: vectorImage, minMajor: minVectorComputeMajor, minDriverAPI: minPortableDriverAPI,
}

type realNumber interface{ float32 | float64 }

// Kernels registers portable real vector arithmetic and reductions for SM 5.0 and newer.
// Devices below the PTX baseline and unsupported operators resolve normally
// to ErrUnsupportedKernel. Only an optimized module compatibility rejection
// can choose another CUDA variant, before any kernel launches.
func Kernels() backend.KernelProviderFunc {
	return func(r *dispatch.Registry) error {
		if err := registerVector(r, vector.Float32(), "f32"); err != nil {
			return err
		}
		if err := registerVector(r, vector.Float64(), "f64"); err != nil {
			return err
		}
		if err := registerLinalg(r, linalg.Float32(), dispatch.Key{Device: device.KindCUDA, DType: descriptor.Float32, Layout: descriptor.Strided}, "f32"); err != nil {
			return err
		}
		if err := registerLinalg(r, linalg.Float64(), dispatch.Key{Device: device.KindCUDA, DType: descriptor.Float64, Layout: descriptor.Strided}, "f64"); err != nil {
			return err
		}
		if err := registerSparse(r, sparse.Float32(), dispatch.Key{Device: device.KindCUDA, DType: descriptor.Float32, Layout: descriptor.CSR}, "f32"); err != nil {
			return err
		}
		if err := registerSparse(r, sparse.Float64(), dispatch.Key{Device: device.KindCUDA, DType: descriptor.Float64, Layout: descriptor.CSR}, "f64"); err != nil {
			return err
		}
		return registerNumeric(r)
	}
}
func registerVector[T realNumber](r *dispatch.Registry, o vector.Operations[T], suffix string) error {
	key := dispatch.Key{Device: device.KindCUDA, DType: view.DTypeOf[T](), Layout: descriptor.Strided}
	axpyFn := vector.AXPYKernel[T](func(ctx context.Context, k compute.KernelContext, y, x view.Vector[T], alpha T) error {
		return runVector(ctx, k, "axpy_"+suffix, y, x, alpha)
	})
	for _, op := range []dispatch.Operation[vector.AXPYKernel[T]]{o.AXPYOp, o.AXPYAsyncOp} {
		if err := register(r, op, key, axpyFn); err != nil {
			return err
		}
	}
	scaleFn := vector.ScaleKernel[T](func(ctx context.Context, k compute.KernelContext, x view.Vector[T], alpha T) error {
		return runVector(ctx, k, "scale_"+suffix, x, x, alpha)
	})
	for _, op := range []dispatch.Operation[vector.ScaleKernel[T]]{o.ScaleOp, o.ScaleAsyncOp} {
		if err := register(r, op, key, scaleFn); err != nil {
			return err
		}
	}
	copyFn := vector.CopyKernel[T](func(ctx context.Context, k compute.KernelContext, y, x view.Vector[T]) error {
		return runVector(ctx, k, "copy_"+suffix, y, x, 0)
	})
	for _, op := range []dispatch.Operation[vector.CopyKernel[T]]{o.CopyOp, o.CopyAsyncOp} {
		if err := register(r, op, key, copyFn); err != nil {
			return err
		}
	}
	if err := register(r, o.ScaleByScalarAsyncOp, key, vector.ScaleByScalarKernel[T](func(ctx context.Context, k compute.KernelContext, x, alpha view.Vector[T]) error {
		return runVector(ctx, k, "scale_scalar_"+suffix, x, alpha, 0)
	})); err != nil {
		return err
	}
	if err := registerReductions(r, key, o, suffix); err != nil {
		return err
	}
	if err := registerExtended(r, key, o, suffix); err != nil {
		return err
	}
	return registerExtrema(r, o, key, suffix)
}
func register[F any](r *dispatch.Registry, op dispatch.Operation[F], key dispatch.Key, fn F) error {
	return dispatch.Register(r, op, key, dispatch.Candidate[F]{ID: "cuda-ptx", Driver: driverName, Requires: []device.Feature{vectorPTX}, Deterministic: true, Kernel: fn})
}

func runVector[T realNumber](ctx context.Context, k compute.KernelContext, name string, y, x view.Vector[T], alpha T) error {
	return runVectorExtended(ctx, k, name, y, x, alpha, 0, nil)
}
func runVectorExtended[T realNumber](ctx context.Context, k compute.KernelContext, name string, y, x view.Vector[T], alpha, beta T, scalar *view.Vector[T]) error {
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
	var ab *buffer
	if scalar != nil {
		raw, err := k.Buffer(scalar.Buffer())
		if err != nil {
			return err
		}
		var ok bool
		ab, ok = raw.(*buffer)
		if !ok || ab.dev != d {
			return memory.ErrInvalidBuffer
		}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || yb.closed || xb.closed || ab != nil && ab.closed {
		return memory.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if y.Len() == 0 {
		return nil
	}
	if !d.info.HasFeature(vectorPTX) {
		return fmt.Errorf("%w: compute capability %d.0+ and CUDA driver API 9.0+ required", backend.ErrUnsupportedCapability, minVectorComputeMajor)
	}
	if err := d.loadModuleLocked(&d.vectorModule, portableVector); err != nil {
		return err
	}
	var queue uintptr
	if native := k.NativeStream(); native != nil {
		s, ok := native.(*nativeStream)
		if !ok || s.dev != d {
			return backend.ErrUnsupportedCapability
		}
		queue = s.handle
	} else {
		queue, err = d.synchronousQueueLocked()
		if err != nil {
			return err
		}
	}
	size := view.DTypeOf[T]().Size()
	var aux uint64
	if ab != nil {
		aux = ab.ptr + uint64(scalar.Offset()*size)
	}
	err = d.launchLocked(&d.vectorModule, name, launchArgs{
		stream: queue, n: y.Len(), ys: y.Stride(), xs: x.Stride(),
		y: yb.ptr + uint64(y.Offset()*size), x: xb.ptr + uint64(x.Offset()*size),
		alpha: float64(alpha), beta: float64(beta), aux: aux, f32: size == 4,
	})
	if k.NativeStream() == nil {
		return errors.Join(err, d.waitQueueLocked(queue))
	}
	return err
}
