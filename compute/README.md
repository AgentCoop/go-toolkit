# Compute

A typed numerical execution layer for Go, with native CPU and NVIDIA CUDA
backends. Algorithms express numerical operations against an execution
context rather than implementing a separate algorithm for each device.

The package provides explicit device selection, typed kernel dispatch,
host and device memory views, synchronous operations, and asynchronous
streams and events. It does not silently transfer data or fall back to
another device.

- [Architecture](#architecture)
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
| [compute](.) | Runtime, device discovery and opening, execution bindings and stream lifecycle. |
| [ops/vector](ops/vector) | Typed vector operations: arithmetic, updates, reductions and scalar-dependent operations. |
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
new work and draining active work.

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
implementation for comparison or smaller workloads.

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
transfers. Staging is allocated per transfer. Dot results use input precision;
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
| Device storage | Host memory | CUDA device buffers |
| Vector arithmetic and updates | FP32, FP64, complex64, complex128 | FP32, FP64 |
| Dot, conjugate dot, Euclidean norm | Supported | Supported for real types |
| Device-resident scalar operations | Host-resident scalar views | Device-resident scalar views |
| Synchronous execution | Yes | Yes |
| Asynchronous streams and events | Go queues | Native CUDA streams and events |
| Parallelism | Automatic workers for eligible vector kernels | GPU thread blocks and grids |

The CPU backend bounds the worker count by `GOMAXPROCS` and the input size;
small vectors use serial execution. CPU reductions currently use serial
implementations. See [vector operations](ops/vector/README.md) for precise
operation and type coverage.

The CUDA backend uses the driver API with embedded PTX modules, selected
according to the actual GPU and driver capabilities:

| PTX module | Minimum target | Driver API requirement |
| --- | --- | --- |
| Portable baseline (PTX 6.0) | SM 5.0 | CUDA 9.0 |
| Optimized warp reductions (PTX 7.0) | SM 6.0 | CUDA 11.0 |

The runtime selects the compatible module; applications do not hardcode a
specific GPU architecture. `cuda.NewPortable()` requests the baseline path.
The native implementation currently targets Linux amd64 with cgo and a
working NVIDIA driver; the CUDA toolkit is not required to compile these
embedded kernels. The CUDA backend is unavailable on unsupported builds.
See [CUDA backend documentation](backend/cuda/README.md) for the exact
requirements, kernel selection and diagnostics.

The current implemented numerical kernel surface is primarily vectors.
Matrix and sparse views provide storage/layout descriptions, but dense
and sparse linear algebra kernels, additional accelerators and higher-level
solvers are not yet part of the implemented backend.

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

`y = y + αx`, with the same input length and numerical precision for all
backends. Time in **µs/op**.

| Precision | Elements | CPU (1 worker) | CPU (auto) | CUDA resident | CUDA + transfers |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1,024 | 0.812 | **0.804** | 7.835 | 30.028 |
| FP32 | 1,048,576 | 425.547 | **109.529** | 120.681 | 2,243.690 |
| FP32 | 8,388,608 | 3,491.728 | 1,678.783 | **847.456** | 16,325.093 |
| FP64 | 1,024 | 0.819 | **0.811** | 6.429 | 28.382 |
| FP64 | 1,048,576 | 444.855 | **122.137** | 231.233 | 4,251.459 |
| FP64 | 8,388,608 | 4,526.541 | 3,781.460 | **1,751.836** | 32,362.946 |

- **CPU1:** registers kernels with exactly one worker.
- **CPUAuto:** registers the default parallel-capable CPU kernels.
- **CUDAResident:** both inputs are already on the GPU; each timed call
  completes before the next iteration.
- **CUDATransfer:** uploads both input vectors, executes the operation and
  downloads the updated destination on every timed iteration.

On this machine, CPU dispatch is faster for small vectors; for the
largest measured vector, resident CUDA is about **1.98× faster for FP32**
and **2.16× faster for FP64** than the automatic CPU backend. Repeating
host/device transfers eliminates those gains.

### Reductions: dot product and Euclidean norm

FP64, time in **µs/op**. The CPU reduction implementation is serial,
so the speedups in this table are relative to that implementation, not
to an optimized multi-core reduction library.

| Operation | Elements | CPU | CUDA resident | CUDA + transfers |
| --- | ---: | ---: | ---: | ---: |
| Dot | 65,536 | 159.450 | **43.191** | 265.735 |
| Dot | 1,048,576 | 2,521.163 | **180.129** | 2,866.510 |
| Norm2 | 65,536 | 201.833 | **115.482** | 229.340 |
| Norm2 | 1,048,576 | 3,282.446 | **675.987** | 2,039.824 |

Resident CUDA dot product is about **14.0× faster** at 1,048,576 elements.
Even in the resident mode, the synchronous reduction returns a host scalar
and includes its readback. The transfer mode also includes vector uploads.
An asynchronous device-scalar pipeline avoids that intermediate readback.

### Stream batching

Repeated CUDA vector scaling with resident buffers. Compare blocking
calls with a batch of asynchronous submissions followed by one
synchronization. Both modes complete the same number of operations.
Elapsed time is divided by the batch size; the following values are
**µs/kernel**, not µs/batch.

| Elements | Batch | Blocking | Asynchronous | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 6.765 | 6.374 | 1.06× |
| 1,024 | 32 | 6.916 | 2.301 | 3.01× |
| 1,024 | 128 | 6.609 | 2.165 | 3.05× |
| 1,048,576 | 1 | 155.086 | 153.484 | 1.01× |
| 1,048,576 | 32 | 158.689 | 147.461 | 1.08× |
| 1,048,576 | 128 | 159.352 | 144.680 | 1.10× |

Batching reduces repeated launch/synchronization overhead. It is most
beneficial when kernels are short, and has less impact when the numerical
work itself dominates latency. This is an ordered single-stream benchmark,
not a measurement of concurrent execution across independent streams.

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
  -bench '^BenchmarkVectorBackends$/^(FP32|FP64)$/^AXPY$/^n=(1024|1048576|8388608)$/^(CPU1|CPUAuto|CUDAResident|CUDATransfer)$' \
  -benchtime=100ms -count=3 -cpu=16

# CPU vs CUDA reductions.
go test ./compute/backend/cuda -run '^$' \
  -bench '^BenchmarkReductionBackends$/^FP64$/^(Dot|Norm2)$/^n=(65536|1048576)$/^(CPU|CUDAResident|CUDATransfer)$' \
  -benchtime=100ms -count=3 -cpu=16

# Blocking calls vs stream batching.
go test ./compute/backend/cuda -run '^$' \
  -bench '^BenchmarkCUDAStreamBatch$' \
  -benchtime=100ms -count=3 -cpu=16
~~~

Use a longer `-benchtime`, more repetitions and a quiet system for
performance-regression investigations. The benchmark suite also includes
additional operations and sizes beyond the selected cases reported here.

## Build and test

From the repository root:

~~~bash
# Unit and integration tests.
go test ./...

# Race detector, including CPU queues and lifecycle.
go test -race ./...

# CPU-only build with CUDA native support disabled.
CGO_ENABLED=0 go test ./...

# Explicit real-GPU checks, including PTX module loading.
CUDA_REQUIRE_GPU=1 CUDA_CACHE_DISABLE=1 go test -count=1 ./compute/backend/cuda
~~~

Read more about [backend contracts](backend/README.md),
[dispatch](dispatch/README.md), [descriptors](descriptor/README.md),
[memory](memory/README.md), [views](view/README.md),
[streams and events](stream/README.md), and
[vector operations](ops/vector/README.md).
