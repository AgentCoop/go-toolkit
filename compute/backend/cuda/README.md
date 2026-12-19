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
Device discovery records the name, total global memory, compute capability
and supported CUDA driver API version (via cuDriverGetVersion).
Memory allocation and byte transfers are available on any working CUDA device
supported by the driver. Allocation returns uninitialized storage.
The real vector kernels support a portable baseline of compute capability 5.0
(Maxwell) or newer and CUDA driver API 9.0 or newer: AXPY, Scale, Copy, Dot, DotConj, Norm1, Norm2 and NormInf
for float32 and float64, including signed input strides, broadcast reads and
exact aliases. DotConj shares the real Dot implementation.
Discovery reports the exact compute capability (e.g. `cuda.cc6.1`),
CUDA API version (e.g. `cuda.api13.0`), and eligibility features
`cuda.vector_ptx` and `cuda.reduction_warp_ptx7` where applicable. These
features indicate compatibility, not successful JIT compilation. AXPY uses separate round-to-nearest
multiply/add, not FMA. Unsupported kernels (including complex types on older drivers)
and GPUs below the baseline fail through the existing dispatcher. There is
no implicit CPU fallback or staging.

## PTX module variants

| Module | PTX ISA | Minimum compute capability | Minimum CUDA driver API |
| --- | --- | --- | --- |
| vector.ptx | 6.0 | 5.0 | 9.0 |
| reduction.ptx | 6.0 | 5.0 | 9.0 |
| reduction_warp.ptx | 7.0 | 6.0 | 11.0 |

`cuda.New()` automatically prefers compatible optimized variants;
`cuda.NewPortable()` forces the original baseline modules. The generic
module descriptor records minimum compute capability and driver API version,
image bytes and its variant ID. A successful selection is cached per opened
context and module family. If an optional optimized image is rejected with
CUDA_ERROR_NO_BINARY_FOR_GPU or CUDA_ERROR_UNSUPPORTED_PTX_VERSION at module
load time, the portable CUDA module can be selected before any kernel launch.
Invalid PTX, OOM, missing JIT compiler, other errors and kernel launch failures
are propagated; they are not retried on another implementation. No CPU fallback
is introduced.

## Reduction pipeline

Both reduction modules use a grid-stride traversal with 256 threads per block.
The portable implementation reduces via a shared-memory binary tree. The newer
PTX 7.0 tier uses warp shuffles to exchange 32-bit words (including both halves
of each FP64 accumulator), then uses shared memory for only eight warp partials
and one block-wide barrier. All 32 warp lanes participate, including lanes with
no input elements. The first launch emits one partial per
block (at most 1024); a second single-block launch combines the partials when
needed. The context lazily allocates and reuses an 8200-byte workspace
containing disjoint partial and scalar-result storage. It is reclaimed by
context destruction. Synchronous execution holds the device lock over both
stages and the result read, preventing concurrent operations from reusing the
workspace prematurely. Cancellation is checked between stages; a launched
native kernel cannot be interrupted.

Dot accumulates in the input precision and returns that precision. All norms
accumulate and return float64, including float32 inputs. The fixed reduction
order is deterministic for each variant, but the two GPU variants and the CPU
parallel or serial loop may associate additions differently and need not be bit-identical. Norm1 and NormInf propagate NaN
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

## Kernel classification

Use the [CUDA kernel source index](kernels/README.md) and
[semantic catalog](../../docs/kernel-catalog.md) to locate entry points by
contract rather than PTX module name. The generator test profile validates
the native entry inventory against the machine-readable taxonomy and the
numerical-domain source owners. BLAS levels, sparse, elementwise, reduction,
indexing, convert, memory and random have separate source domains.

## Build and verification

The elementwise and reduction kernels are generated from device-only PTX
templates. The baseline uses PTX ISA 6.0 and target `sm_50`; the optimized
reduction module uses PTX ISA 7.0 and target `sm_60`. Both reduction images
are generated from the same arithmetic template and expose identical entry
points and launch ABI.
The native driver loads the NUL-terminated embedded PTX using
`cuModuleLoadData` and JIT-compiles it for the actual GPU. Each of the vector and reduction modules is loaded
lazily once per opened CUDA context and reused by subsequent operations.
The toolkit is not required for normal builds or runtime; the installed
NVIDIA driver must include its PTX JIT compiler. Missing JIT support, unsupported
PTX versions and module-load errors are reported without CPU fallback.
All PTX regeneration uses the single Python entry point
`kernels/generate.py`. Regenerate every module from this directory
(Python 3 and the CUDA 12.9 toolkit):

```sh
go generate
```

Regenerate only the portable vector and both reduction images without a CUDA
toolkit:

```sh
python3 kernels/generate.py --module vector --module reduction
```

The `--module` option is repeatable. Without it, all four PTX images are
generated and validated before any existing image is replaced. The compiler
can be selected with `--nvcc` or the `NVCC` environment variable.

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
- `module_test.go`: module capability selection, safe fallback, forced portable
  mode and real hardware verification of both variants.
- `hardware_test.go`: real NVIDIA driver integration and numerical verification.
- `benchmark_test.go`: elementwise CPU and CUDA performance comparisons.
- `reduction_benchmark_test.go`: reduction CPU and CUDA performance comparisons,
  plus a separate baseline-vs-warp benchmark.

Simulated-driver tests require neither CUDA nor cgo and cannot skip because a
GPU is missing. The separate `hardware_test.go` integration test
opens the native NVIDIA provider (no CPU fallback), verifies device memory
transfers with offsets, compares FP32 and FP64 AXPY, Scale and Copy against
host reference results across 4099 elements (multiple CUDA blocks), tests
reductions across the capped grid and IEEE exceptional/very large/very small
values, and exercises independent native CUDA contexts on the same GPU.

Hardware discovery skips when CUDA is unavailable in the ordinary test suite.
Below compute capability 5.0 or CUDA API 9.0, device storage is tested but vector
execution is skipped. With `CUDA_REQUIRE_GPU=1`, a working NVIDIA driver and successful
PTX kernel execution are required; neither condition may silently skip. Use `-count=1`
to bypass Go's test result cache when validating the installed driver.

Verified both baseline and optimized variants by forcing uncached PTX JIT on
a Quadro P2000 (SM 6.1) with NVIDIA driver 580.196.11 (CUDA API 13.0) on Linux. Other architectures are covered by simulated
dispatch and launch tests, not actual GPU execution.
To benchmark reductions, including scalar return costs, run:

```sh
CUDA_REQUIRE_GPU=1 go test ./compute/backend/cuda -run '^$' \
  -bench '^BenchmarkReductionBackends$' -benchtime=70ms -count=3 -cpu="$(nproc)"
```

CPU1 uses one worker; CPUAuto uses parallel reductions; CUDAResident excludes
vector uploads, while CUDATransfer includes them. Initialization and module/
scratch warmup are excluded. Both CUDA modes include synchronous execution
and scalar readback. Reported MB/s counts logical input bytes, not actual GPU
or PCIe traffic.


To require the newer module and test both versions on actual hardware:

```sh
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_WARP_PTX=1 CUDA_CACHE_DISABLE=1 \
  go test ./compute/backend/cuda -run '^TestCUDAHardwarePTXVariants$' -count=1 -v
```

Compare the two reduction implementations on the same GPU:

```sh
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_WARP_PTX=1 \
  go test ./compute/backend/cuda -run '^$' \
  -bench '^BenchmarkReductionPTXVariants$' -benchtime=70ms -count=3 -cpu="$(nproc)"
```

The benchmark verifies which variant was actually loaded and includes only
device-resident input execution and scalar readback. The newer module reduces
shared-memory traffic and synchronization, but is not guaranteed faster for
every architecture, operation or vector size. On the Quadro P2000 the measured
results were mixed; portable mode remains available for workloads where it wins.


## Native asynchronous execution

Execution.NewStream creates a nonblocking CUDA stream. Stream-aware vector
and reduction kernels launch into the provided stream, without synchronizing
the entire context after each launch. CUDA events provide query, wait and
stream-to-stream dependencies. Each stream has independent reusable reduction
scratch; Norm2 performs all passes and finalization on the device in both
portable and warp-shuffle PTX modules. The synchronous APIs remain unchanged.
UploadAsync and DownloadAsync use native page-locked staging allocations,
not Go memory retained by native code. See [stream contracts](../../stream/README.md)
for host publication and ownership rules.

```sh
CUDA_REQUIRE_GPU=1 CUDA_CACHE_DISABLE=1 go test -count=1   ./compute/backend/cuda -run 'TestCUDAHardware(Stream|Async)'
CUDA_REQUIRE_GPU=1 go test ./compute/backend/cuda -run '^$'   -bench '^BenchmarkCUDAStreamBatch$' -benchtime=200ms -count=3
```

## Additional kernels and memory reuse

FP32 and FP64 kernels also support Fill, AXPBY, Add/Sub/Mul/Div, Swap,
Sum, Min/Max/ArgMin/ArgMax, GEMV/GEMM/GER/SYRK, triangular solves and
canonical CSR SpMV/SpMM. Ordered extrema are synchronous. Triangular solves
precheck non-unit diagonals; a singular matrix leaves the right-hand side
unchanged. Asynchronous solve errors are deferred to a host completion
boundary; already queued dependent work is not automatically cancelled.

Each context caches resolved native function handles and retains bounded
exact-size device allocations; pinned host staging is cached after DMA
completion. The stream high-water marks trigger draining and reuse.
See `MemoryOptions`, `Execution.MemoryStats` and `Execution.TrimMemory`.
Native graph capture supports fixed AXPY/Scale sequences only; use
`PrepareVectorGraph`, launch into an explicit stream, and close the graph.
The native graph API is optional. Most kernels are functional reference implementations; GEMM also offers
a shared-memory tiled path, without vendor-library or Tensor Core tuning.


## Extended numerical PTX

`kernels/sources/numerical.cu` is compiled into the embedded `numerical.ptx` image
with CUDA 12.9, PTX ISA 8.8, virtual target SM 5.0 and FMA contraction disabled.
The driver JIT still selects the actual machine code for the GPU. Registration
requires `cuda.numerical_ptx8.8` (compute capability 5.0+ and CUDA Driver API
12.9+). Original portable and warp-reduction PTX modules remain independently
eligible, including on earlier drivers. Unsupported new kernels fail dispatch;
there is no CPU fallback or hidden operand transfer.

The additional image contains FP32/FP64 transforms (including double-precision
libdevice transcendental calculations), conversion, random fills, fused dot
pairs, stable normalization, checked gather/scatter and sparse triangular
solves, and diagonal extraction. All work executes on device; the checked
synchronous operations return only a four-byte status to the host. Their
single-thread reference implementations are not tuned for large inputs.
Normalize and DotPair use one cooperative 256-thread block. These reference
kernels prioritize numerical functionality, not maximum GPU throughput.

The Level 3 sources under `kernels/sources/blas/level3/` are included in
the numerical module and add 44 entry
points: the nine classical Level 3 routines, tiled GEMM and a triangular-diagonal
validation kernel for each of FP32, FP64, complex64 and complex128.
The tiled GEMM uses 16×16 shared-memory tiles and is selected for larger
products; real legacy GEMM retains the portable fallback. The Level 1
sources include native ROTG/ROTMG generation and application with
resident parameters as well as complex legacy vector operations.
Complex operands remain resident in their interleaved representation.
The Level 3 launch ABI carries complex coefficients and structured
operation flags; existing portable entry points and their parameter
layout are unchanged. Triangular solves validate the diagonal in one
entry before parallel execution over independent right-hand sides.
A checked four-byte status is staged for asynchronous completion.
See [the Level 3 documentation](../../ops/linalg/README.md) for the complete
operation contracts and limitations.

Regenerate the checked-in image explicitly (CUDA 12.9 toolkit required only
for regeneration):

```sh
python3 compute/backend/cuda/kernels/generate.py --module numerical --nvcc /usr/local/cuda/bin/nvcc
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 CUDA_CACHE_DISABLE=1 \
  go test -count=1 -run '^(TestNumerical|TestLevel3)' ./compute/backend/cuda
```

The Python generator checks the emitted PTX version, target and address size
so the driver compatibility floor cannot silently change. It disables GNU feature macros during compilation
to avoid conflicting CUDA 12.9/new-glibc math declarations. Normal Go builds
do not run nvcc.
