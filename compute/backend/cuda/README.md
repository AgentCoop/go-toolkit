# CUDA backend

Linux amd64 + cgo. The NVIDIA driver is loaded lazily from `libcuda.so.1`
through dlopen, not from the CUDA toolkit's stub library. CPU-only builds
and imports still work without CUDA or cgo. Discovery fails with
`backend.ErrUnavailable` if the library cannot be loaded or initialized.
The process caches the first load/initialization result; restart after fixing
the driver.

Each opened device owns an independent CUDA context. Context-bound native
calls push/pop the context inside one cgo invocation, restoring the calling
OS thread's previous context. A device mutex serializes synchronous native
operations including memory release. Context destruction reclaims any
remaining allocations and modules. No asynchronous work outlives Run.

The provider uses stable Driver API entry points (not the CUDA runtime API).
Device discovery records the name, total global memory and compute capability.
Memory allocation and byte transfers are available on any working CUDA device
supported by the driver. Allocation returns uninitialized storage.
The initial vector kernels are deliberately restricted to Pascal SM 6.1
(including Quadro P2000): AXPY, Scale and Copy for float32 and float64,
including signed input strides, broadcast reads and exact aliases. AXPY uses
separate round-to-nearest multiply/add, not FMA. Unsupported kernels, including
dot/norm/complex or other GPU architectures, fail through the existing
dispatcher. There is no implicit CPU fallback or staging.

## Usage

```go
// Imports: context, compute, compute/backend/cuda, compute/device,
// compute/ops/transfer, compute/ops/vector, compute/view.
ctx := context.Background()
rt, err := compute.New(ctx,
    compute.Options{}.WithBackend(cuda.New()),
    compute.Options{}.WithKernels(cuda.Kernels()),
)
// Check each returned error before proceeding.
defer rt.Close()
dev, err := rt.Open(ctx, device.ID{Kind: device.KindCUDA, Driver: "nvidia", Ordinal: 0})
exec, err := rt.Execution(dev)
xb, err := exec.Allocate(ctx, 3*8)
defer xb.Close()
yb, err := exec.Allocate(ctx, 3*8)
defer yb.Close()
x, err := view.NewBufferVector[float64](xb, 3)
y, err := view.NewBufferVector[float64](yb, 3)
err = transfer.Upload(ctx, x, []float64{1, 2, 3})
err = transfer.Upload(ctx, y, []float64{10, 20, 30})
err = vector.AXPY64(ctx, exec, y, x, 2)
out := make([]float64, 3)
err = transfer.Download(ctx, out, y) // [12 24 36]
```

Typed transfers require contiguous device vectors and equal host lengths;
raw buffer byte reads and writes also support offsets. Native views support
zero-copy slicing, strides, reshape and matrix metadata, but host element
access panics with ErrHostAccess.

## Build and verification

The six kernels are generated from a short device-only PTX template and
assembled by NVIDIA ptxas. The checked-in cubin is embedded in Go, so the
toolkit is not required for normal builds. Regenerate from this directory:

```sh
PATH=/usr/local/cuda-12.9/bin:$PATH go generate
cuobjdump -symbols kernels/vector.sm61.cubin
```

The PTX source avoids the CUDA 12.9 host-header incompatibility with newer
glibc releases on Kali. Offline assembly also avoids requiring driver JIT
support for the toolkit's newer PTX version. Image generation uses the
CUDA 12.9 toolkit; CUDA 13 removed offline compilation for Pascal.

```sh
go test ./compute/backend/cuda -v
CUDA_REQUIRE_GPU=1 go test ./compute/backend/cuda -run TestCUDAHardware -v
```

The regular test suite uses a simulated driver for lifecycle, transfer,
dispatch and launch arguments. Real hardware tests skip when the driver is
unavailable (with CUDA_REQUIRE_GPU=1, lack of a usable driver is a failure).
For non-SM-6.1 hardware the hardware test can verify storage but skips the
vector image. No GPU execution benchmark has been validated without a driver.
