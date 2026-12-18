# Backend provider API

Status: provider/device contracts, the portable CPU provider and the root
runtime's synchronous and asynchronous execution API, typed kernel registration
and vector kernels are implemented. Stream interfaces live in compute/stream.

## Design

A backend is a provider of physical or logical compute devices. A numerical
kernel is an implementation of an operation on a compatible device. Separate
these two roles: a portable Go kernel and an OpenBLAS kernel can both operate
on an existing CPU device without creating two CPU devices.

These objects have distinct lifetimes:

| Object | Role | Lifetime |
|---|---|---|
| backend.Provider | Device discovery and opening | Reusable configuration |
| device.ID / device.Info | Address within runtime / detached metadata snapshot | Value |
| backend.Device | Open native/provider handle | Owned by runtime until closed |
| compute.Device | Opaque runtime-local identity of one successful open | Owned by runtime |
| compute.Execution | Explicit device binding | Runtime-scoped |
| compute.KernelContext | Borrowed provider handle for trusted kernel code | Call-scoped |

Like the repository's other packages, concrete provider constructors return
concrete pointers. Provider and Device interfaces exist here because the
compute runtime legitimately consumes interchangeable implementations.

## Implemented contracts

```go
type Provider interface {
    Name() string
    Kind() device.Kind
    Discover(ctx context.Context) ([]device.Info, error)
    Open(ctx context.Context, id device.ID) (Device, error)
}

type Device interface {
    Info() device.Info
    Close() error
}
```

Name is a stable machine identifier used as device.ID.Driver, not a marketing
name. Kind is the device family (CPU, CUDA, ROCm, or a future custom kind).
A provider cannot advertise a different kind or its name under a discovered ID.
One provider can expose multiple ordinals.

Examples: cpu/go:0, cuda/nvidia:0, cuda/nvidia:1.
These are diagnostic labels, not globally unique hardware identifiers. The
runtime owns an additional identity for each opened handle, so devices opened
in different runtimes or reopened after Close cannot be confused.

```go
type ID struct {
    Kind    Kind
    Driver  string
    Ordinal int
}

type Info struct {
    ID            ID
    Name          string
    Vendor        string
    CapacityBytes uint64
    Features      []Feature
}
```

ID.Validate validates syntax only; runtime membership must be checked separately.
Info.Clone detaches feature data, and HasFeature checks a namespaced capability.
Numerical thresholds (e.g. maximum allocation size) should have explicit typed
properties when there is a consumer, not an unrestricted map[string]any.
Feature flags are provider-reported usable capabilities, not promises that every
operator has a matching kernel.

## Discovery and opening

```text
Provider constructed (no device opened)
    |
    +-- Discover(ctx) -> metadata snapshots
    |
    +-- Open(ctx, id) -> owned backend.Device
                             |
                      used by runtime/kernels
                             |
                 stop submission + drain work
                             |
                           Close
```

- Discovery can be repeated and may return an empty list. A provider whose
  driver cannot operate returns an error wrapping ErrUnavailable. Native
  driver probing or initialization may be necessary for discovery.
- ErrDeviceNotFound means a valid ID no longer exists or is not managed by the
  provider; an invalid ID wraps device.ErrInvalidID.
- A successful Open transfers one ownership obligation. On error there is
  no returned live resource. Native resources shared internally across handles
  need reference counting or an equivalent lifecycle scheme.
- The context controls discovery/open, never the full lifetime of the opened
  device. Context cancellation must not implicitly close a successfully opened
  device. No goroutine-local or OS-thread-local current device is exposed to
  users. Native thread affinity is handled internally by the provider.
- The runtime validates discovery results, owns the handle, prohibits new
  work during shutdown, drains active operations and closes all owned device
  handles in reverse publication order. Future child resources (queues, events,
  allocations, factorizations) must be released before their owning device.
  Backend Device.Close is idempotent and logically terminal.
- Independently opened devices and provider discovery may be used concurrently.
  Device work concurrency is constrained by individual capability contracts;
  Close must not race with work. Info is a detached snapshot even after Close.

## Runtime integration

```go
rt, err := compute.New(ctx,
    compute.Options{}.WithBackend(cpu.New()),
    compute.Options{}.WithKernels(cpu.Kernels()),
)
// Handle err before using rt.
defer rt.Close()

dev, err := rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"})
// Handle err.
exec, err := rt.Execution(dev)
// Handle err.
err = exec.Run(ctx, func(ctx context.Context, call compute.KernelContext) error {
    // Borrow call.Device() only while this callback runs.
    return nil
})
```

See the tested example in [../example_test.go](../example_test.go). Registration
is explicit and does not discover or open devices. Every successful Open
creates a separate opaque runtime-owned identity, even with an equal device.ID.
The runtime rejects copied or foreign device handles. No package singleton
exists. The current API supports runtime-level release only.

Run acquires a lease before invoking a synchronous callback on the calling
goroutine. An already-cancelled context prevents admission; running callbacks
cooperate with cancellation and return their own result. Errors and panics
propagate, and the lease is released even on panic. Independent Run calls may
overlap; kernels and callers must coordinate any shared mutable data and
backend-specific synchronization. Native device work must finish before the
callback returns.

Close rejects new work and waits for accepted discovery, opening and execution
calls. If a handle is opened during shutdown, the runtime releases it rather
than publishing it. It attempts every device close, preserves cleanup errors
and is idempotent under concurrent calls. Close has no timeout and must not be
called from an admitted callback or provider call on that same runtime.

## Kernel registration: separate from device ownership

The dispatcher selects operations rather than asking a backend to interpret a
generic command. Avoid a giant Backend interface with Add, GEMM, SpMV, FFT,
Solve and every future operation as methods. Avoid Execute(string, []any),
which erases types and makes validation and extension difficult.

Implemented kernel-provider interface:

```go
type KernelProvider interface {
    RegisterKernels(*dispatch.Registry) error
}
```

It may be implemented by the same concrete object as Provider, or by separate
providers (BLAS, SIMD, cuBLAS and others). Runtime construction invokes explicitly
registered kernel hooks against a writable registry, validates conflicts, then
freezes it. Adding an operator does not change Provider or Device. Candidate
eligibility must include compatible device provider/driver and input metadata.

Typed vector operator signature (see compute/ops/vector):

```go
type AXPY64Kernel func(ctx context.Context, call compute.KernelContext,
    y, x view.Vector[float64], alpha float64) error
```

KernelContext is a call-scoped borrowed execution token that exposes
the opened provider handle to trusted kernel implementations. It is constructed
by the runtime only while holding a device lease (through the
implemented Execution.Run bridge). A native kernel can assert a
narrow provider-specific handle type after dispatch has validated compatibility.
The handle cannot be retained or closed by a kernel. For asynchronous submission,
the necessary leases must instead be retained until completion. The user-facing
Execution itself does not hand out raw closeable provider handles.

## Planned optional device capabilities

Do not add all capabilities to Device. A non-allocating CPU provider that
operates on borrowed Go slices can already run the initial CPU operations.
Discover capabilities using narrow structural Go interfaces rather than a
mandatory function table with dummy unsupported methods.

### Memory allocation

Proposed provider-side API in memory:

```go
type AllocationRequest struct {
    SizeBytes uint64
    Alignment uint64 // zero = provider default; otherwise power of two
}

type Allocator interface {
    Allocate(ctx context.Context, req AllocationRequest) (Allocation, error)
}

type Allocation interface {
    SizeBytes() uint64
    Close() error
}
```

An opened backend.Device may additionally implement memory.Allocator. The raw
allocation is opaque provider storage, not a public Buffer. The runtime wraps
it in an owned buffer with runtime/device identity and bounds. Alignment, size
overflow and provider address-size conversion must be validated. No native
pointer is required by the common contract. Typed host storage can instead be
borrowed or independently owned; arbitrary typed values must not be cast from
unaligned/raw byte allocations.

Provider-side raw copy capability shapes, also proposed:

```go
type Copier interface {
    Copy(ctx context.Context, dst Allocation, dstOffset uint64,
        src Allocation, srcOffset, sizeBytes uint64) error
}

type HostTransfer interface {
    Upload(ctx context.Context, dst Allocation, dstOffset uint64,
        src []byte) error
    Download(ctx context.Context, dst []byte,
        src Allocation, srcOffset uint64) error
}
```

A provider implements only the contracts it supports. The runtime validates
allocation ownership, range bounds and aliasing before copying; Copy is initially
same-open-device and overlap is rejected unless a future contract specifies it.
Upload/Download are raw byte transfers, not dtype conversion. These calls are
initially synchronous; no backend may retain a Go slice pointer after return.
Cross-device transfer is an explicit higher-level operation (host staging or
a future peer-copy capability), never a kernel dispatch fallback.

### Asynchronous execution

When justified by an accelerator consumer, add stream.Factory on an opened
device and queue/event contracts (sketch):

```go
type Factory interface {
    NewQueue(ctx context.Context) (Queue, error)
}

type Queue interface {
    Synchronize(ctx context.Context) error
    Record(ctx context.Context) (Event, error)
    WaitEvent(ctx context.Context, event Event) error
    Close() error
}

type Event interface {
    Wait(ctx context.Context) error
    Close() error
}
```

An actual kernel submits work to a borrowed provider queue through its
native implementation; there is no generic untyped Submit(op, args) in Queue.
Record/WaitEvent express dependencies between ordered queues (only compatible
events on the same opened device initially). Synchronize and Event.Wait return
deferred execution failures. Canceling a wait does not cancel submitted device
work. Event/queue lifetimes must hold all pending resource and dependency
references until safe release; Close must never free in-flight resources.
A synchronous device implements no queue methods.

## Open errors and policy

Use errors.Is with ErrUnavailable, ErrDeviceNotFound, ErrUnsupportedCapability,
ErrClosed and device.ErrInvalidID (wrapping native error detail where useful).
Return context cancellation/deadline errors from context-aware operations.
Unsupported optional capabilities are reported by the runtime at the point of
use; CPU must not report a queue just because a GPU provider requires one.
A kernel failure is not a reason to run another kernel after mutating data.
No implicit device fallback, memory transfer or global default device.

## What to implement next

Portable CPU execution, typed dispatch, borrowed host views, owned CUDA device
storage, synchronous transfers and the portable PTX vector operations and reductions
are implemented. Next add complex and dense/sparse linear algebra kernels,
extend GPU architecture coverage, and introduce streams only when a consumer
requires asynchronous execution.

## CUDA backend

See [cuda/README.md](cuda/README.md) for the dynamically loaded NVIDIA driver,
private context lifecycle, optional device allocation capability and portable PTX vector kernels.

## Portable CPU parallelism

`cpu.Kernels()` automatically partitions large AXPY, Scale and Copy operations
across Go scheduler workers (up to `runtime.GOMAXPROCS(0)`). Small vectors run
inline. `cpu.KernelsWithWorkers(1)` selects the serial baseline; positive limits
cap workers per operation, and zero selects automatic parallelism.
Each worker owns a disjoint logical output range; all workers finish before the
operation returns. Cancellation may leave multiple partially written ranges.
Dot and norm reductions remain serial to preserve the existing accumulation
order and robust norm semantics. Workers use plain Go, without cgo or explicit
SIMD. The worker limit is per operation, not a global concurrency quota.

To measure the CPU and CUDA implementations on the same real vectors:

```sh
CUDA_REQUIRE_GPU=1 go test ./compute/backend/cuda -run '^$' \
    -bench '^BenchmarkVectorBackends$' -benchtime=100ms -count=3 -cpu="$(nproc)"
```

The benchmark reports serial CPU (CPU1), automatic multicore CPU (CPUAuto),
device-resident CUDA (CUDAResident), and CUDA including input uploads and
output download (CUDATransfer). Both FP32 and FP64 are covered. Allocation,
initialization, warmup and correctness checks are outside the timed interval;
CUDA kernel dispatch and synchronization are inside it. The reported MB/s is
logical kernel traffic, not measured physical memory or PCIe bandwidth.
Without CUDA_REQUIRE_GPU=1, unavailable CUDA cases are skipped while CPU
benchmarks run normally.

## Asynchronous queue capability

An opened device may implement stream.Factory (from compute/stream). Both
the CPU and CUDA devices do. The factory returns a provider-side stream.Stream,
which accepts ordered submissions and returns stream.Event markers. These
markers have exactly the same Ready, Wait(context.Context), and Close contract
as runtime-owned events. The root runtime wraps handles only to enforce
ownership, admission, and shutdown; CPU scheduling and native CUDA event
waiting are backend implementation details. Devices without the capability
return ErrUnsupportedCapability from Execution.NewStream. Optional asynchronous
transfers are exposed by stream.TransferStream.

See [stream contracts](../stream/README.md) for ordering and lifetime.
