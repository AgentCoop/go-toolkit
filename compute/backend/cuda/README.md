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
The real vector kernels support a portable baseline of compute capability 5.0
(Maxwell) or newer: AXPY, Scale, Copy, Dot, DotConj, Norm1, Norm2 and NormInf
for float32 and float64, including signed input strides, broadcast reads and
exact aliases. DotConj shares the real Dot implementation.
Discovery reports the exact compute capability (e.g. `cuda.cc6.1`) and the
architecture eligibility feature `cuda.vector_ptx`. Eligibility does not
guarantee driver JIT availability. AXPY uses separate round-to-nearest
multiply/add, not FMA. Unsupported kernels (including complex scalar types)
and GPUs below the baseline fail through the existing dispatcher. There is
no implicit CPU fallback or staging.

## Reduction pipeline

The reduction module uses a grid-stride traversal with 256 threads per block
and a fixed shared-memory binary tree. The first launch emits one partial per
block (at most 1024); a second single-block launch combines the partials when
needed. The context lazily allocates and reuses an 8200-byte workspace
containing disjoint partial and scalar-result storage. It is reclaimed by
context destruction. Synchronous execution holds the device lock over both
stages and the result read, preventing concurrent operations from reusing the
workspace prematurely. Cancellation is checked between stages; a launched
native kernel cannot be interrupted.

Dot accumulates in the input precision and returns that precision. All norms
accumulate and return float64, including float32 inputs. The fixed reduction
order is deterministic on a given kernel implementation but need not match
the CPU serial association or bit pattern. Norm1 and NormInf propagate NaN
even in the presence of infinity. Norm2 first computes max(abs(x)), then
accumulates sum((x/scale)^2) for finite nonzero scale, and returns
scale*sqrt(sum). NaN, infinity and zero are returned before division.
This avoids premature squaring overflow/underflow; an actually unrepresentable
norm may still overflow or underflow when rounded to float64. Norm2 reads
two scalar results back to the host and performs the final square root and
scaling there. The other reductions read one scalar. Empty vectors return zero
without loading a module, allocating scratch or launching kernels.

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

The elementwise and reduction kernels are generated from device-only PTX
templates. The checked-in PTX uses ISA version 6.0 with a minimum target of
`sm_50`.
The native driver loads the NUL-terminated embedded PTX using
`cuModuleLoadData` and JIT-compiles it for the actual GPU. Each of the vector and reduction modules is loaded
lazily once per opened CUDA context and reused by subsequent operations.
The toolkit is not required for normal builds or runtime; the installed
NVIDIA driver must include its PTX JIT compiler. Missing JIT support, unsupported
PTX versions and module-load errors are reported without CPU fallback.
Regenerate the portable PTX from this directory (Python 3 only):

```sh
go generate
```

The baseline PTX avoids a separate cubin for each GPU architecture, but it does
not exploit architecture-specific instructions such as Tensor Core operations.
The first kernel invocation includes JIT/module-load overhead; benchmarks warm
up the GPU before timing. A future optimized cubin may be added as an optional
candidate, without eliminating the portable PTX path.

```sh
go test ./compute/backend/cuda -v
CUDA_REQUIRE_GPU=1 go test ./compute/backend/cuda -run '^TestCUDAHardware$' -count=1 -v
```

The tests are separated by responsibility:

- `fake_driver_test.go`: simulated Driver API and fault injection, test-only.
- `helpers_test.go`: shared assertions, device setup and vector contract checks.
- `provider_test.go`: provider lifecycle, buffer ownership and concurrent cleanup.
- `vector_test.go`: simulated vector dispatch, architecture eligibility, module
  reuse, cancellation and launch/JIT errors.
- `reduction_test.go`: fixed-tree launch geometry, reusable workspace, numerical
  edge cases, empty reductions, cancellation and simulated native failures.
- `hardware_test.go`: real NVIDIA driver integration and numerical verification.
- `benchmark_test.go`: elementwise CPU and CUDA performance comparisons.
- `reduction_benchmark_test.go`: reduction CPU and CUDA performance comparisons.

Simulated-driver tests require neither CUDA nor cgo and cannot skip because a
GPU is missing. The separate `hardware_test.go` integration test
opens the native NVIDIA provider (no CPU fallback), verifies device memory
transfers with offsets, compares FP32 and FP64 AXPY, Scale and Copy against
host reference results across 4099 elements (multiple CUDA blocks), tests
reductions across the capped grid and IEEE exceptional/very large/very small
values, and exercises independent native CUDA contexts on the same GPU.

Hardware discovery skips when CUDA is unavailable in the ordinary test suite.
Below compute capability 5.0, device storage is tested but vector execution is
skipped. With `CUDA_REQUIRE_GPU=1`, a working NVIDIA driver and successful
PTX kernel execution are required; neither condition may silently skip. Use `-count=1`
to bypass Go's test result cache when validating the installed driver.

Verified by forcing uncached PTX JIT on a Quadro P2000 (SM 6.1) with NVIDIA
driver 580.196.11 on Linux. Other architectures are covered by simulated
dispatch and launch tests, not actual GPU execution.
To benchmark reductions, including scalar return costs, run:

```sh
CUDA_REQUIRE_GPU=1 go test ./compute/backend/cuda -run '^$' \
  -bench '^BenchmarkReductionBackends$' -benchtime=70ms -count=3 -cpu="$(nproc)"
```

CPU uses the existing serial reduction implementations; CUDAResident excludes
vector uploads, while CUDATransfer includes them. Initialization and module/
scratch warmup are excluded. Both CUDA modes include synchronous execution
and scalar readback. Reported MB/s counts logical input bytes, not actual GPU
or PCIe traffic.
