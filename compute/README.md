# Compute

A typed numerical execution layer for Go, with native CPU and NVIDIA CUDA
backends. Algorithms express numerical operations against an execution
context rather than implementing a separate algorithm for each device.

The package provides explicit device selection, typed kernel dispatch,
host and device memory views, synchronous operations, and asynchronous
streams and events. It does not silently transfer data or fall back to
another device.

- [Architecture](#architecture)
- [Computational kernel taxonomy](docs/kernel-taxonomy.md)
- [Current kernel catalog](docs/kernel-catalog.md)
- [CUDA kernel source domains](backend/cuda/kernels/README.md)
- [Dynamic computation graphs](graph/README.md) · [Architecture](docs/dynamic-computation-graphs.md)
- [Synchronous execution](#synchronous-execution)
- [Asynchronous execution](#asynchronous-execution)
- [Backend capabilities](#backend-capabilities)
- [Benchmarks](#benchmarks)
- [Build and test](#build-and-test)

## Architecture

![Compute architecture: numerical algorithms, operations, runtime, dispatch, device and backend layers](docs/diagrams/architecture.svg)

The separation between algorithms, operation APIs and kernel implementations
allows the same numerical code to target different devices. For example, an
iterative solver can express its inner loop using vector updates, dot products
and norms. CPU kernels operate on Go slices; CUDA kernels operate on device
buffers. The solver explicitly chooses where its working data lives.

### Package responsibilities

| Package | Responsibility |
| --- | --- |
| [compute](.) | Runtime, device discovery and opening and individual closure, execution bindings and stream lifecycle. |
| [ops/vector](ops/vector) | Typed vector operations: arithmetic, updates, reductions and scalar-dependent operations. |
| [ops/linalg](ops/linalg) | Dense matrix products, rank updates and triangular solves. |
| [ops/lapack](ops/lapack) | Dense factorizations, linear systems, least squares and spectral decompositions. |
| [ops/sparse](ops/sparse) | CSR storage, assembly, sparse products, diagonal extraction and triangular solves. |
| [ops/scalar](ops/scalar) | Resident typed scalar arithmetic and real transforms. |
| [ops/elementwise](ops/elementwise) | Real-valued strided vector transforms. |
| [ops/reduction](ops/reduction) | Fused dot pairs and ordered batched reductions. |
| [ops/scan](ops/scan) | Inclusive/exclusive prefix and segmented scans. |
| [ops/sorting](ops/sorting) | Stable value sorting and argsort with explicit scratch. |
| [ops/convert](ops/convert) | Explicit same-device precision conversion. |
| [ops/random](ops/random) | Explicit-seed uniform and standard normal fills. |
| [ops/tensor](ops/tensor) | Contiguous indexed mapping, deterministic adjoints, fused row normalization/LogSoftmax/Max, dropout masks (FP32/64). |
| [plan](plan) | Reusable host-side stream submission sequences. |
| [graph](graph) | Immutable computation DAGs with memory-hazard inference and bounded single-device multi-stream execution. |
| [ops/transfer](ops/transfer) | Explicit upload and download between host and device storage. |
| [descriptor](descriptor) | Type, layout and operation metadata. |
| [dispatch](dispatch) | Typed operation tokens and kernel selection. |
| [device](device) | Device identity, kind, driver and capabilities. |
| [memory](memory) | Buffer allocation, ownership and memory domains. |
| [view](view) | Typed views of host slices or device buffers, including vector and matrix layouts. |
| [stream](stream) | Backend-independent stream, event and asynchronous transfer contracts. |
| [backend](backend) | Device provider and kernel registration contracts. |
| [backend/cpu](backend/cpu) | Native Go kernels and CPU work queues. |
| [backend/cuda](backend/cuda) | CUDA Driver API, device allocation, PTX kernels and native streams/events. |

### Execution and dispatch

1. Register the required backend providers and kernel implementations when
   creating a runtime. Its kernel registry is then frozen.
2. Discover devices with `Runtime.Devices` and open a selected device with
   `Runtime.Open`. An opened device owns backend-specific resources.
3. Obtain an execution binding with `Runtime.Execution`. It associates
   operations with the device and the runtime's kernel registry; there is no
   process-wide current device.
4. A typed operation selects a compatible kernel using its operation token,
   primary operand type and layout, device kind, driver and required features.
   Kernel priority and deterministic eligibility participate in selection.
5. The selected kernel executes directly or is submitted through a stream.
   Synchronous and asynchronous operations have distinct dispatch tokens.

A missing compatible kernel is an error. A failed kernel is not retried on
another device. Opening the same device ID twice creates separate handles;
operands must belong to the appropriate opened device.

### Data and ownership

A view describes an existing allocation or Go slice; it does not own it.
The CPU backend works with host slices. CUDA uses explicit device buffers
allocated through an execution binding. Transfers are explicit operations.

Keep buffers and their views valid until all operations using them have
completed. Do not write host or device data concurrently with conflicting
queued operations. Close streams and buffers before closing their runtime. A CUDA buffer close
may synchronize other pending native work on its device.
The runtime also closes its owned resources during shutdown, after rejecting
new work and draining active work. Individual devices can be drained and closed
with `dev.Close()` without shutting down the runtime or its other devices.
Use `Runtime.Discover` for partial discovery results when optional providers
fail; `Runtime.Devices` retains strict error handling.

For iterative algorithms, allocate working storage once, upload initial
data, perform repeated numerical operations where the data resides, and
download only what the host actually needs. This avoids paying the cost of
host/device transfers for every vector operation.

## Synchronous execution

A synchronous operation returns only after its work completes. A host scalar
returned by a reduction is immediately available to the caller. This is the
simplest interface for ordinary numerical code.

The examples below use two small error-checking helpers:

~~~go
func must[T any](value T, err error) T {
    check(err)
    return value
}

func check(err error) {
    if err != nil {
        panic(err)
    }
}
~~~

### Native Go CPU

The following example performs AXPY (\(y \leftarrow y + \alpha x\)) and
then computes a dot product.

~~~go
ctx := context.Background()
rt := must(compute.New(ctx,
    compute.Options{}.WithBackend(cpu.New()),
    compute.Options{}.WithKernels(cpu.Kernels()),
))
defer func() { check(rt.Close()) }()

dev := must(rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"}))
exec := must(rt.Execution(dev))

x := must(view.NewVector(dev, []float64{1, 2, 3}))
data := []float64{10, 20, 30}
y := must(view.NewVector(dev, data))

ops := vector.Float64()
check(ops.AXPY(ctx, exec, y, x, 2))
dot := must(ops.Dot(ctx, exec, x, y))

fmt.Println(data, dot) // [12 24 36] 168
~~~

`cpu.Kernels()` uses automatic worker selection for supported vector
operations. Use `cpu.KernelsWithWorkers(1)` to register a serial CPU
worker policy for comparison or smaller workloads. Eligible contiguous real
AXPY/Scale calls also use AVX2 or AVX-512F when supported.
Use `cpu.PortableKernelsWithWorkers(1)` to disable SIMD.

Runnable example (including imports and the asynchronous CPU continuation):
[main.go](docs/examples/sync_cpu/main.go).

~~~bash
go run ./compute/docs/examples/sync_cpu
~~~

### Synchronous CUDA

Register `cuda.New()` and `cuda.Kernels()`, select a CUDA device, allocate
device buffers and upload data using the transfer operations. The
synchronous vector API itself remains unchanged: the execution binding and
operand views determine the selected implementation.

For example, after creating the device vectors shown in the CUDA example
below, the corresponding blocking sequence is:

~~~go
check(transfer.Upload(ctx, x, []float64{1, 2, 3}))
check(transfer.Upload(ctx, y, []float64{10, 20, 30}))

ops := vector.Float64()
check(ops.AXPY(ctx, exec, y, x, 2))
dot := must(ops.Dot(ctx, exec, x, y))

result := make([]float64, 3)
check(transfer.Download(ctx, result, y))
fmt.Println(result, dot) // [12 24 36] 168
~~~

Runnable example: [main.go](docs/examples/sync_cuda/main.go).

~~~bash
go run ./compute/docs/examples/sync_cuda
~~~

On CUDA, returning a Go scalar from a synchronous reduction requires making
that result available on the host. For a scalar consumed by later device
kernels, prefer the asynchronous, device-resident form.

## Asynchronous execution

![Synchronous calls wait individually; asynchronous calls queue ordered work and synchronize at the result boundary](docs/diagrams/execution.svg)

A stream is an ordered queue associated with an execution binding.
The root runtime manages streams through backend-independent contracts;
each backend must explicitly provide a stream factory.
Asynchronous calls submit operations to a stream; success at submission
does not by itself guarantee completion. Independent host work can run
while submitted work is pending.

| API | Meaning |
| --- | --- |
| `exec.NewStream(ctx)` | Create an execution queue for a supported backend. |
| `ops.AXPYAsync(ctx, s, ...)` | Submit a typed operation to the queue. |
| `s.Record(ctx)` | Record an event after previously submitted operations. |
| `s.WaitEvent(ctx, event)` | Order later operations after an event, without a host-side wait for its completion. |
| `event.Ready()` | Poll completion and observe deferred errors. |
| `event.Wait(ctx)` | Wait for the event from the host. |
| `s.Synchronize(ctx)` | Wait at the stream's completion boundary. |
| `Close()` | Release the stream or event resource. |

Operations submitted to one stream execute in order. Separate streams
on the same opened device have no implicit ordering; use events to express dependencies. Concurrency
and overlap across streams depend on the backend, dependencies and hardware.

Cancellation of a wait does not cancel already accepted work. Errors may
be returned immediately when submitting a command or later when observing
completion. Always check both. In particular, CPU queues retain execution
errors and skip later work after a failure.

### Asynchronous CPU

The CPU backend implements the same queue abstraction using native Go.
Continuing the synchronous CPU example:

~~~go
s := must(exec.NewStream(ctx))
defer func() { check(s.Close()) }()

check(ops.ScaleAsync(ctx, s, y, 0.5))
check(ops.AXPYAsync(ctx, s, y, x, 1))

// Independent host work can be done here.
check(s.Synchronize(ctx))
fmt.Println(data) // [7 14 21]
~~~

Do not access the affected elements of `data` until the queue has completed.

### Asynchronous CUDA: device-resident scalar pipeline

![CUDA pipeline with explicit upload, AXPY, dot product, event dependency, scalar-driven scale and download](docs/diagrams/scalar-pipeline.svg)

The example below demonstrates the key advantage for numerical algorithms:
the result of a reduction is itself a device operand, so another kernel can
consume it without copying a scalar to the CPU and forcing an intermediate
host synchronization.

~~~go
ctx := context.Background()
rt := must(compute.New(ctx,
    compute.Options{}.WithBackend(cuda.New()),
    compute.Options{}.WithKernels(cuda.Kernels()),
))
defer func() { check(rt.Close()) }()

dev := must(rt.Open(ctx, device.ID{Kind: device.KindCUDA, Driver: "nvidia"}))
exec := must(rt.Execution(dev))

xb := must(exec.Allocate(ctx, 3*8))
defer func() { check(xb.Close()) }()
yb := must(exec.Allocate(ctx, 3*8))
defer func() { check(yb.Close()) }()
db := must(exec.Allocate(ctx, 8))
defer func() { check(db.Close()) }()

x := must(view.NewBufferVector[float64](xb, 3))
y := must(view.NewBufferVector[float64](yb, 3))
dot := must(view.NewBufferVector[float64](db, 1))

a := must(exec.NewStream(ctx))
defer func() { check(a.Close()) }()
b := must(exec.NewStream(ctx))
defer func() { check(b.Close()) }()

ops := vector.Float64()
check(transfer.UploadAsync(ctx, a, x, []float64{1, 2, 3}))
check(transfer.UploadAsync(ctx, a, y, []float64{10, 20, 30}))
check(ops.AXPYAsync(ctx, a, y, x, 2))
check(ops.DotAsync(ctx, a, x, y, dot))

// Stream B must wait for the dot product generated by stream A.
ready := must(a.Record(ctx))
defer func() { check(ready.Close()) }()
check(b.WaitEvent(ctx, ready))
check(ops.ScaleByScalarAsync(ctx, b, y, dot))

result := make([]float64, 3)
check(transfer.DownloadAsync(ctx, b, result, y))
check(b.Synchronize(ctx))
fmt.Println(result) // [2016 4032 6048]
~~~

Runnable example: [main.go](docs/examples/async_cuda/main.go).

~~~bash
go run ./compute/docs/examples/async_cuda
~~~

CUDA uses native streams, events and pinned host staging for asynchronous
transfers. Reusable staging and pending-transfer limits bound the caches and
queue backlog. Dot results use input precision;
norm results use float64. Asynchronous reductions use a one-element view for
the result, and CUDA asynchronous Norm2 completes its reduction on the GPU. An upload snapshots the host source; a download destination can
be read only after the relevant host completion boundary has published the
data. Synchronizing the downloading stream, as above, is sufficient. A
device-side event dependency alone does not publish a downloaded Go slice.

One stream is sufficient when all kernels depend directly on one another.
The two-stream example illustrates dependency management; it does not imply
that dependent kernels can run concurrently. Independent numerical work
can use additional streams where beneficial.

## Backend capabilities

| Capability | Native Go CPU | NVIDIA CUDA |
| --- | --- | --- |
| Arithmetic, AXPY/AXPBY, Scale, Fill, Copy, Swap | FP32, FP64, complex64/128 | Real (portable), complex (numerical PTX) |
| Dot, DotConj, Sum, Norm1/2/Inf | Parallel, real and complex | Real (portable), complex (numerical PTX) |
| BLAS Level 1 rotations, ASUM, IAMAX, mixed dot and real scaling | Applicable real/complex dtypes | Same (numerical PTX) |
| Min, Max, ArgMin, ArgMax | Real; synchronous | Real; synchronous |
| BLAS Level 2 (dense, banded, packed) | Applicable real/complex dtypes | Same (numerical PTX; basic real routines also portable) |
| BLAS Level 3 (GEMMEx, SYMM, HEMM, SYRKEx, SYR2K, HERK, HER2K, TRMM, TRSMEx) | Real and complex | Real and complex (numerical PTX) |
| [LAPACK core](ops/lapack/README.md) (LU, Cholesky, QR/LQ, pivoted QR, least squares, Hermitian eigenproblem, SVD) | Real and complex | Real and complex (numerical PTX) |
| Legacy GEMM, SYRK, TRSM | Real and complex | Real (portable), complex (numerical PTX) |
| Canonical CSR SpMV, SpMM | Real and complex | Real; int32 structure |
| Resident scalar arithmetic | Real and complex | Real (portable), complex (numerical PTX) |
| Elementwise math, arithmetic, comparisons, predicates and masks | Real and complex (ordered math real only) | Same (numerical PTX) |
| Resident reductions: sum/product/mean, statistics, counts, extrema | Real and complex (extrema/LogSumExp real only) | Same (numerical PTX) |
| Prefix and segmented scans | Real, complex, signed/unsigned 32/64-bit integers | Same (numerical PTX) |
| Stable sort/argsort | Real, signed/unsigned 32/64-bit integers | Same (numerical PTX) |
| Gather, Scatter, Normalize | Real and complex | Real (numerical PTX) |
| Fused DotPair; batched Dot and Norm2 | Real and complex | Real and complex (DotPair requires numerical PTX) |
| Matrix Copy, Scale, Fill, TransposeCopy; batched GEMV | Real and complex | Real (portable), complex (numerical PTX) |
| Batched GEMM | Real and complex | Real (portable), complex (numerical PTX) |
| COO to CSR, CSR to CSC | Host assembly | Explicit host assembly and upload |
| Sparse value update, diagonal, sparse TRSV | Real and complex | Real (indexed update, diagonal, TRSV require numerical PTX) |
| FP32/64 and complex precision conversion | Both | FP32/64 (numerical PTX) |
| Seeded uniform and standard normal fills | Real | Real (numerical PTX) |
| Asynchronous streams and events | Bounded Go queues | Native CUDA streams/events |
| SIMD | AVX2/AVX-512F for eligible real AXPY/Scale | GPU grid-stride kernels |
| Reusable execution | Prepared operations and plans | Prepared operations, plans and restricted native graphs |
| Storage | Borrowed Go slices | Owned buffers, bounded device and pinned-host caches |

CPU work is partitioned according to input size and the worker policy, with a
shared extra-worker budget. Reductions merge partial results in a fixed order
for a fixed policy, using scaled sums of squares for Norm2. Floating-point
results can differ between precisions, backends and worker counts. Use
`rt.ExecutionWithOptions(dev, compute.ExecutionOptions{Deterministic: true})`
to require deterministic-eligible dispatch candidates.

The CUDA backend uses embedded PTX selected by actual GPU and driver capabilities:

| PTX module | Minimum target | Driver API requirement |
| --- | --- | --- |
| Portable baseline (PTX 6.0) | SM 5.0 | CUDA 9.0 |
| Optimized warp reductions (PTX 7.0) | SM 6.0 | CUDA 11.0 |
| Additional numerical kernels (PTX 8.8) | SM 5.0 | CUDA 12.9 |

Applications do not hardcode a GPU architecture. `cuda.NewPortable()` requests
the baseline path for the original kernel families. The separate numerical
module is capability-gated and does not change the existing PTX requirements.
Native CUDA currently targets Linux amd64 with cgo and a
working NVIDIA driver; the toolkit is not required for normal builds.
See [CUDA backend documentation](backend/cuda/README.md).

### Dense and sparse algebra

Use the same execution binding for matrix operations, e.g.:

~~~go
a := must(view.NewMatrix(dev, []float64{1, 2, 3, 4}, 2, 2))
x := must(view.NewVector(dev, []float64{2, 3}))
out := []float64{0, 0}
y := must(view.NewVector(dev, out))
check(linalg.Float64().GEMV(ctx, exec, y, a, x, 1, 0))
// out = [8, 18]
~~~

This example uses CPU host storage. On CUDA, construct matrix views over
allocated device buffers. The same GEMV operation works on those views.
GEMM computes `C = alpha*A*B + beta*C`; SYRK updates the full matrix
using the transpose (not a conjugate transpose). TRSV and TRSM solve
triangular systems in place and detect zero non-unit diagonals.
The full [BLAS Level 3 API](ops/linalg/README.md) additionally supports
transpose/conjugate-transpose options, triangular side/diagonal selection,
symmetric and Hermitian multiplication, and selected-triangle rank updates.
These operations have corresponding asynchronous methods and real/complex
CPU and CUDA implementations.
CSR matrices use canonical, sorted, unique column indices within each row.
Use `sparse.Host` to adapt a host CSR view or `sparse.NewDeviceCSR` to upload
the structure and values; close device CSR storage when finished.

These are functional reference kernels, not tiled vendor BLAS implementations.
Higher-level factorizations, iterative solvers and automatic kernel fusion
are outside this layer.

### Additional numerical operations

The expanded operation packages support a larger set of device-resident
numerical pipelines. For example, with distinct scalar views `aa` and `bb`,
the coefficient and vector update can remain on the device:

~~~go
ops := vector.Float64()
check(ops.DotAsync(ctx, s, r, r, aa.Vector()))
check(ops.DotAsync(ctx, s, p, ap, bb.Vector()))
check(scalar.Float64().DivAsync(ctx, s, aa, bb))
check(ops.AXPYByScalarAsync(ctx, s, x, p, aa.Vector()))
check(s.Synchronize(ctx))
~~~

In-place scalar arithmetic updates the first operand. Real transforms accept
an explicit destination and source, including exact aliasing. Indexed
gather/scatter and CSR triangular solves return a checked synchronous result;
they report invalid indices or singular non-unit diagonals before modifying
the output. Batched APIs submit items in order; they are reference compositions,
not yet a single native batched kernel. COO/CSR/CSC structure construction
is host-side; uploads remain explicit. See [numerical capabilities](ops/README.md)
for full contracts and backend coverage.

### Prepared operations and repeated execution

Prepare operands and resolve a kernel once, then reuse it with varying
coefficients. The call still validates live operands.

~~~go
ops := vector.Float64()
axpy := must(ops.PrepareAXPY(ctx, exec, y, x))
scale := must(ops.PrepareScale(ctx, exec, y))
p := must(plan.New(exec,
    func(ctx context.Context, s *compute.Stream) error {
        return axpy.Submit(ctx, s, 2)
    },
    func(ctx context.Context, s *compute.Stream) error {
        return scale.Submit(ctx, s, 0.5)
    },
))
s := must(exec.NewStream(ctx))
defer func() { check(s.Close()) }()
check(p.Submit(ctx, s))
check(s.Synchronize(ctx))
~~~

A plan replays submissions on the host. A native CUDA graph can instead
capture fixed AXPY/Scale kernels with fixed resident operands and coefficients:

~~~go
g := must(cuda.PrepareVectorGraph(ctx, exec,
    cuda.GraphAXPY(y, x, 2.0),
    cuda.GraphScale(y, 0.5),
))
defer func() { check(g.Close()) }()
check(g.Launch(ctx, s))
check(s.Synchronize(ctx))
~~~

Graph preparation requires the optional CUDA driver graph APIs. Capture is
restricted to these operators, not arbitrary callbacks, transfers or
data-dependent execution. Keep borrowed operand buffers alive. Graph and
plan submission do not implicitly wait for completion.

### Memory and submission limits

`cuda.NewWithMemoryOptions` configures reusable device and pinned memory
caches and pending staging high-water marks. Default cache limits are 64 MiB
(device) and 32 MiB (pinned), with 64 MiB or 1024 pending transfers per stream.
These limits bound retained cache/backlog, not total live GPU allocations.
Inspect and release caches via `exec.MemoryStats(ctx)` and
`exec.TrimMemory(ctx)`. CPU queues have configurable capacity through
`cpu.NewWithQueueCapacity`; cancellable admission and queue stats are
available through the stream contracts. CUDA synchronous operations submit
to a private stream; host admission and resource retirement still use
device locking, and buffer retirement may synchronize the entire context.

## Benchmarks

Measurements on a single physical machine, using the real NVIDIA driver
and the native Go CPU backend. These are measured results rather than
theoretical hardware estimates.

| Environment | Configuration |
| --- | --- |
| CPU | AMD Ryzen 7 8700F, 8 cores / 16 logical CPUs |
| GPU | NVIDIA Quadro P2000, 5 GiB VRAM, SM 6.1 |
| NVIDIA driver | 580.196.11 |
| Go | go1.24.0, linux/amd64 |
| GOMAXPROCS | 16 |
| Samples | 3 runs, 100 ms minimum per benchmark case |

Each latency in the following tables is the median of the three reported
samples (`ns/op` converted to µs). Smaller values are better. Results
depend on the workload, driver, hardware, precision, data placement and
host scheduling; they are not universal crossover thresholds.

[Full benchmark output, including allocations and logical throughput](docs/benchmarks/results.txt).

### Vector update: AXPY

`y = y + αx`. Latency in **µs/op**.

| Precision | Elements | Portable CPU1 | CPU1 | CPUAuto | CUDA resident | CUDA + transfers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 16 | **0.332** | 0.353 | 0.360 | 7.386 | 27.116 |
| FP32 | 1,024 | 0.764 | 0.362 | **0.358** | 7.721 | 33.161 |
| FP32 | 1,048,576 | 429.880 | 76.313 | **37.785** | 118.524 | 2176.701 |
| FP32 | 8,388,608 | 3525.123 | 1696.952 | 1658.769 | **853.259** | 16294.176 |
| FP64 | 16 | **0.332** | 0.359 | 0.363 | 6.255 | 23.576 |
| FP64 | 1,024 | 0.778 | 0.403 | **0.400** | 6.130 | 28.937 |
| FP64 | 1,048,576 | 461.279 | 266.341 | **71.059** | 222.381 | 4215.937 |
| FP64 | 8,388,608 | 4131.287 | 3710.564 | 3732.586 | **1681.411** | 32304.882 |

- **CPUPortable1:** one worker, SIMD disabled.
- **CPU1:** one worker, SIMD eligible.
- **CPUAuto:** default worker policy and SIMD eligibility.
- **CUDAResident:** inputs are already on GPU; each call completes before the next.
- **CUDATransfer:** uploads both vectors, executes and downloads on each iteration.

### Reductions: dot product and Euclidean norm

FP64 latency in **µs/op**.

| Operation | Elements | CPU1 | CPUAuto | CUDA resident | CUDA + transfers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dot | 65,536 | 41.004 | 51.530 | **34.851** | 248.023 |
| Dot | 1,048,576 | 642.762 | **119.210** | 154.871 | 2858.589 |
| Norm2 | 65,536 | 202.658 | 164.706 | **99.328** | 207.123 |
| Norm2 | 1,048,576 | 3253.022 | **543.796** | 631.331 | 1957.957 |

At 1,048,576 elements, CPUAuto Dot is 21.15× faster and Norm2 is 6.04× faster than the previous serial CPU measurements. This is a comparison between benchmark runs, not a controlled microarchitectural experiment. The synchronous CUDA reduction includes host scalar readback.

### Stream batching

Repeated resident vector scaling; latency in **µs/kernel**, not per batch.

| Elements | Batch | Blocking | Asynchronous | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 5.918 | 6.156 | 0.96× |
| 1,024 | 32 | 6.106 | 2.067 | 2.95× |
| 1,024 | 128 | 5.974 | 1.946 | 3.07× |
| 1,048,576 | 1 | 152.984 | 153.329 | 1.00× |
| 1,048,576 | 32 | 152.883 | 143.194 | 1.07× |
| 1,048,576 | 128 | 154.741 | 143.701 | 1.08× |

Batching reduces repeated synchronization overhead; it is most effective for short kernels. This benchmark uses one ordered stream, not concurrent streams.

[Previous benchmark results](docs/benchmarks/before-refactor.txt) are retained for comparison.

### Prepared submissions and graph replay

FP64 Scale, 32 kernels per completed batch. Capture and preparation are outside the timer.

| Elements | Async µs/kernel | Prepared µs/kernel | Graph µs/kernel | Async / prepared / graph allocs per batch |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 2.369 | 1.789 | 1.086 | 224 / 128 / 2 |
| 1,048,576 | 152.423 | 156.289 | 157.377 | 224 / 128 / 2 |

Prepared submission bypasses repeated dispatch resolution; graph replay replaces the batch of host submissions with one native launch. Large kernels remain dominated by GPU execution.

### Measurement methodology

- Setup, buffer allocation, initialization and correctness checks are
  outside the timer; transfers are timed only in the designated transfer
  scenarios, apart from the synchronous reduction scalar readback.
- CPUAuto uses the default worker policy rather than forcing all logical
  CPUs to participate in every kernel. The input size limits parallel work.
- The reported latency includes the public API/dispatch and completion
  overhead, not just device-side kernel execution time.
- The Go benchmark's `MB/s` is logical operation throughput using the
  declared byte count, not measured DRAM or PCIe bus bandwidth.
- `B/op` and `allocs/op` describe Go allocations, not GPU memory usage.
  For stream experiments these are per batch. Asynchronous submission can
  increase host allocations even while improving completed-kernel throughput.

### Reproduce

From the repository root, require a physical CUDA device so an unavailable
driver cannot silently turn GPU tests or benchmarks into skips.

~~~bash
export CUDA_REQUIRE_GPU=1

# Native CPU vs CUDA, FP32 and FP64 AXPY.
go test ./compute/backend/cuda -run '^$' \
  -bench '^BenchmarkVectorBackends$/^(FP32|FP64)$/^AXPY$/^n=(16|1024|1048576|8388608)$/^(CPUPortable1|CPU1|CPUAuto|CUDAResident|CUDATransfer)$' \
  -benchtime=100ms -count=3 -cpu=16

# CPU vs CUDA reductions.
go test ./compute/backend/cuda -run '^$' \
  -bench '^BenchmarkReductionBackends$/^FP64$/^(Dot|Norm2)$/^n=(65536|1048576)$/^(CPU1|CPUAuto|CUDAResident|CUDATransfer)$' \
  -benchtime=100ms -count=3 -cpu=16

# Blocking calls vs stream batching.
go test ./compute/backend/cuda -run '^$' \
  -bench '^BenchmarkCUDAStreamBatch$' \
  -benchtime=100ms -count=3 -cpu=16

# Prepared submissions versus native graph replay.
CUDA_REQUIRE_GRAPH=1 go test ./compute/backend/cuda -run '^$' \
  -bench '^BenchmarkCUDAGraph$' -benchtime=100ms -count=3 -cpu=16
~~~

Use a longer `-benchtime`, more repetitions and a quiet system for
performance-regression investigations. The benchmark suite also includes
additional operations and sizes beyond the selected cases reported here.

## Build and test

The repository-wide [test runner](../scripts/README.md) supports
package-scoped validation as well as dedicated CUDA checks:

~~~bash
python3 scripts/test.py all --package ./compute/...
python3 scripts/test.py cuda cuda-jit generator
python3 scripts/test.py benchmark --package ./compute/backend/cuda --benchmark-require-gpu
~~~

From the repository root, the equivalent individual Go commands are:

~~~bash
# Unit and integration tests.
go test ./...

# Race detector, including CPU queues and lifecycle.
go test -race ./...

# CPU-only build with CUDA native support disabled.
CGO_ENABLED=0 go test ./...

# Explicit real-GPU checks, including PTX module loading and optional graph capture.
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_GRAPH=1 CUDA_REQUIRE_NUMERICAL_PTX=1 CUDA_CACHE_DISABLE=1 go test -count=1 ./compute/backend/cuda
~~~

Read more about [backend contracts](backend/README.md),
[dispatch](dispatch/README.md), [descriptors](descriptor/README.md),
[memory](memory/README.md), [views](view/README.md),
[streams and events](stream/README.md), and
[vector operations](ops/vector/README.md).
