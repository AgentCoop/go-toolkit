# Compute execution backend

Status: provider and device contracts, portable CPU discovery/opening,
runtime ownership, synchronous execution, numerical descriptors, typed kernel
registration/dispatch, borrowed typed host views and production vector
operators are implemented. CUDA discovery, synchronous owned device buffers,
explicit host transfers and portable PTX real vector operations and reductions (SM 5.0+) are implemented.
Ordered CPU and native CUDA streams, completion events, asynchronous transfers,
vector operations and device-resident scalar reductions are implemented.
Dense/sparse linear algebra and other native accelerators are proposals.
Directories with only .gitkeep are reserved, not importable Go packages.
CPU-only builds have no native dependency; CUDA dynamically loads the installed
NVIDIA driver on supported systems. See [backend/README.md](backend/README.md),
[descriptor/README.md](descriptor/README.md), [dispatch/README.md](dispatch/README.md),
[view/README.md](view/README.md) and [ops/vector/README.md](ops/vector/README.md).

## Goals

Provide a reusable hardware-independent execution layer for numerical algorithms,
including FreeSPICE, scientific computing, signal processing and eventual ML.
An algorithm chooses *what* to compute; an operator defines the contract; a
dispatcher selects a kernel; a device backend manages *where* data and work live.

The reference is PyTorch's separation of operator schemas, backend-specific
kernels, dispatch, device management, allocation and accelerator integration:
- [Dispatched operators](https://docs.pytorch.org/tutorials/advanced/dispatcher.html)
- [Accelerator integration](https://docs.pytorch.org/docs/main/accelerator/index.html)
- [Device management](https://docs.pytorch.org/docs/main/accelerator/device.html)

This is not a PyTorch port. Prefer Go's typed functions, explicit execution
contexts and concrete return types. Do not copy its thread-local dispatch state,
Python integration, full tensor API, autograd engine or graph compiler.

## Package boundaries

```text
compute/
    README.md
    runtime.go              Provider composition and device ownership
    device.go               Opaque runtime-owned device identity
    execution.go            Synchronous kernel invocation and leases
    stream.go               Runtime-owned asynchronous stream wrapper
    event.go                Runtime-owned completion event wrapper
    device/                 Device kind, runtime-local identity, capabilities
    descriptor/             Scalar dtype, storage layout, operand metadata
    dispatch/               Typed operation identifiers and kernel registration
    memory/                 Optional allocator and provider buffer contracts
    stream/                 Stream factory, queue, event and transfer contracts
    view/                   Borrowed typed host/device dense views and host sparse views
    backend/                Provider and opened-device contracts
        cpu/                Portable CPU provider and vector kernels
        cuda/               CUDA Driver API provider and portable PTX vector kernels
        rocm/               Future AMD accelerator provider and kernels
    ops/
        vector/             Typed AXPY, scaling, copy, dot products and norms
        linalg/             GEMV, GEMM, triangular solve, factorization contracts
        sparse/             SpMV, sparse triangular solve and factorization contracts
        elementwise/        Unary/binary arithmetic and transformations
        reduction/          Sum, min/max, other reductions
        transfer/           Explicit copies and conversions
```

The root package owns Runtime and Execution, runtime options and device
provider composition. Dispatch/execution policies will be introduced with
their concrete consumers. Further packages (e.g. graph, profiler,
tensor, fft, Metal, Vulkan, FPGA) are deliberately not reserved until a concrete
consumer needs them. CPU SIMD/BLAS implementations are alternative CPU kernels,
not different physical device kinds.

| Existing package | Responsibility after adding compute |
|---|---|
| ds/matrix | Host-side structural storage: dense, COO, CSR, CSC; construction and indexing |
| algo/numeric/linalg | High-level mathematical solvers and factorization strategies using kernels as appropriate |
| algo/numeric/nonlinear | Newton methods, convergence, damping, continuation |
| algo/numeric/dae | Implicit integration algorithms |
| algo/numeric/timestepping | Step selection, rollback, error estimation |
| patterns/registry | Reusable registry infrastructure; optional implementation detail of dispatch |
| lang/di | Application/service composition; no dependency on it in compute |

Ownership of the dependency direction:

```text
application -> algo/numeric -> compute/ops -> compute (runtime)
application -> ds/matrix
application adapters -> ds/matrix and compute/view
application composition -> compute/backend/cpu (or cuda, rocm)
compute/backend/* -> compute/ops, compute and low-level contracts
compute -> compute/{backend, device, descriptor, dispatch, memory, stream}
compute/backend -> compute/device
compute/view -> compute, compute/{device, descriptor}
compute/view -> compute.Buffer (owned device storage)
compute/dispatch -> compute/{device, descriptor}
```

Host matrix packages should not import compute merely to store values; bridge
them with explicit view adapters at the consumer/operator boundary. The root
runtime and operator packages must never import concrete backends. Registration
is explicit at runtime construction, eliminating import cycles and global init
side effects. Backends must not call high-level solver algorithms to implement
the same operator.

## Mapping PyTorch concepts to Go

| PyTorch concept | Proposed counterpart |
|---|---|
| ATen operator schema | Typed operation token plus documented input/output contract |
| Dispatch key and kernel table | Operation ID + device kind + dtype + layout + kernel selection policy |
| CPU / CUDA / accelerator kernels | Registered Go functions or native-library adapters |
| Tensor/storage | Typed views and independently owned buffers; no mandatory tensor |
| Device guard / current device | Explicit runtime-local device and Execution |
| Stream and event | Explicit queue and completion handle, when async is available |
| Allocator | Device-specific memory manager; optional pooling after measurement |
| Autograd and graph compilation | Separate future layers above dispatch, not backend requirements |

## Core contracts (runtime, provider, synchronous execution and dispatch implemented)

### Runtime, devices and execution

A Runtime owns provider registration and opened device resource lifetimes.
It also owns an independent frozen kernel registry.
Multiple runtimes can coexist with different provider configurations.
Execution is a lightweight immutable binding to one device and creates
independent streams on that device; Go context.Context is passed to individual calls separately.

```go
// Package compute/backend.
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

A Provider discovers and opens devices. The opened backend.Device is owned by
the runtime; the user-facing device handle is a separate concrete wrapper with
runtime-local identity. Provider.Name is the driver identifier, distinct from
a device kind or numerical kernel provider. See
[backend/README.md](backend/README.md) for discovery, lifecycle, errors and
optional capability contracts.

Kernel registration is a separate explicit hook (backend.KernelProvider).
Runtime construction invokes those hooks on the builder registry before freezing
and publishing it. Register hooks with compute.Options{}.WithKernels(provider).
Additional CPU kernel providers (e.g. BLAS) can register
kernels without introducing new devices. The runtime consumes an optional memory.Allocator capability for owned device
storage and transfers. Streams are optional via stream.Factory, implemented
by both the CPU and CUDA devices. The runtime has no backend-specific queue or
completion logic.

Working bootstrap (imports: context, compute, compute/backend/cpu, compute/device):

```go
ctx := context.Background()
rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()))
if err != nil { /* return error */ }
defer rt.Close()

dev, err := rt.Open(ctx, device.ID{
    Kind: device.KindCPU, Driver: "go", Ordinal: 0,
})
if err != nil { /* return error */ }
exec, err := rt.Execution(dev)
if err != nil { /* return error */ }

err = exec.Run(ctx, func(ctx context.Context, call compute.KernelContext) error {
    // Execute a typed, synchronous kernel using call.Device() when needed.
    return nil
})
```

The example is intentionally schematic; the tested, runnable AXPY example is in
[example_test.go](example_test.go). New validates configuration but never
discovers/opens devices implicitly. Devices(ctx) returns a detached, sorted
inventory; Open creates a distinct owned handle on each call. Execution rejects
nil, copied or foreign-runtime device handles.

Run invokes the callback inline, acquires a runtime lease, releases it on
return or panic, and returns the callback result unchanged. No task allocation,
worker pool or queue is created by Run. Independent calls are not serialized;
kernels are responsible for any native thread-affinity/queue requirements and
callers for safe access to shared mutable operands. KernelContext is borrowed
and must not escape the callback or close its backend handle.

Runtime.Close stops admission, drains accepted discovery/open/execution
calls, drains streams and events, closes handles in reverse publication order,
joins cleanup errors, and
returns the same terminal result to concurrent/repeated callers. It cannot
interrupt in-flight work. Do not call Close from an admitted callback or provider
call on that runtime. Early per-device release is intentionally not implemented:
the runtime owns all successful opens until shutdown. There is no package
singleton or hidden thread-local current device.


### Operator and kernel registration

An operator has a stable namespaced name (e.g. vector.axpy.f64) and a single
typed Go kernel signature. The definition also documents shapes, layouts,
dtype, device placement, aliasing, mutation, errors and numerical guarantees.
Operator packages validate semantic constraints before dispatch. Backend
implementations are interchangeable only when they satisfy the same semantics.

```go
// Package dispatch.
type Key struct {
    Device device.Kind
    DType  descriptor.DType
    Layout descriptor.Layout
}

type Operation[F any] struct {
    // Opaque identity; constructed with a unique, namespaced name.
}

func Define[F any](name string) Operation[F]
func Register[F any](r *Registry, op Operation[F], key Key,
    candidate Candidate[F]) error
func Resolve[F any](r *Registry, op Operation[F], key Key,
    request Request) (F, error)
```

Go does not support a method introducing independent type parameters; use
generic free functions for registration and lookup. F is the exact function
signature (validate it is a non-nil function at registration); registration
must reject a different operation token using an already-registered name,
even if its function type matches. Define constructs a token without global
registration; the runtime owns name uniqueness.
The internals may erase F in one registry and verify its type when resolving,
but callers and kernels must remain strongly typed. Use one checked assertion
per resolution, not reflection over operands or an []any call boundary.

The registry is populated before publication, then frozen. The implementation
uses an atomic publication flag and immutable maps for lock-free concurrent
resolution. Define rejects invalid names/non-function signatures; registration
checks nonnil functions. Request validates all descriptors and derives its Key
from the documented primary operand. Duplicate
registrations of the same operation/key/implementation ID fail. Multiple
candidates for the same key are valid if implementation IDs differ. Candidates
declare capability and shape/stride constraints, priority, and supported driver
or device family. Their applicability tests must be deterministic and side
effect free.

Resolution:

1. Validate operands (shape, dtype, device ownership, mutability, aliasing).
2. Derive a dispatch key from the operator's documented primary operand.
3. Filter candidates using the complete operand metadata, runtime device
   capabilities, implementation constraints and requested execution policy.
4. Choose the supported candidate by deterministic priority and ID tie-breaker.
5. Invoke the typed kernel. Missing candidates return ErrUnsupportedKernel.

A single DType/Layout is only a coarse indexing key, not the whole type system:
operators with multiple input/output dtypes and layout combinations must
validate every operand and constrain candidate eligibility accordingly.
For heterogeneous operations extend the traits or use a distinct typed token.
Ordinal selects placement, not a separate kernel table.

There is no silent GPU-to-CPU dispatch. A GPU-resident operand cannot be passed
to a host kernel; CPU SIMD -> portable Go is a same-residency fallback.
Changing devices requires an explicit transfer policy/call, not a hidden copy.
Kernel execution errors are not an invitation to retry another kernel (mutation
may already have occurred). Resolve before mutating data.

### Example: AXPY (implemented)

```go
rt, err := compute.New(ctx,
    compute.Options{}.WithBackend(cpu.New()),
    compute.Options{}.WithKernels(cpu.Kernels()),
)
// Open a CPU device, construct an Execution and borrowed vectors x, y.
err = vector.AXPY64(ctx, exec, y, x, alpha)
```

The operation computes y := alpha*x + y. Only y is modified; operands have
matching length and belong to exec's exact opened CPU device. Exact x=y
aliasing is permitted but possible partial overlap and self-overlapping
outputs are rejected before mutation. Empty arrays are valid inputs for
registered kernels. Signed strides and broadcast inputs are supported.

```text
vector.AXPY64(ctx, exec, y, x, alpha)
  -> validate inputs
  -> Execution.Run (borrow provider handle under runtime lease)
     -> resolve vector.Float64().AXPYOp for (cpu, float64, strided)
     -> portable CPU kernel
```

The operation sets Float32, Float64, Complex64 and Complex128 also implement
Scale, Copy, Dot, DotConj, Norm1, Norm2 and NormInf. Providers reuse the stable
typed tokens (e.g. vector.Float64().AXPYOp). See the runnable example and
contracts in [ops/vector/README.md](ops/vector/README.md). Native CUDA, SIMD
and BLAS implementations remain future work.

### Storage, views and device memory

Host-side matrices remain ordinary Go data structures and can expose borrowed
typed views without copying where layout permits. A view is not an allocator.
It references storage, scalar type, shape, strides and offset; layout and
bounds are validated, including overflow and empty dimensions.

Implemented CPU views borrow typed Go slices and bind to the exact opened
compute.Device. Dense, Vector and Matrix support checked storage intervals,
signed strides, non-copying transformations and conservative alias checks.
COO and canonical CSR/CSC borrow separate typed structural arrays and values.
Structural arrays are immutable by contract. See [view/README.md](view/README.md).
Next add owned host and device buffers without changing the operator contract. Raw Go byte storage
must not be reinterpreted as arbitrary typed memory without validated alignment
and layout; prefer typed host allocations. Accelerator memory is opaque and
must never be exposed as a dereferenceable Go pointer or slice.

- A device allocation belongs to exactly one runtime/device and has explicit
  ownership, byte size and lifetime. Views borrow the storage; they do not
  independently free it. Keep the owner alive through each execution.
- Allocations expose explicit Close for release (especially native resources).
  Reject use after release; repeated release is safe. For synchronous execution,
  callers must not concurrently close storage used by a kernel.
- Asynchronous CUDA buffer release drains submitted native work before freeing
  storage. CPU host views borrow Go slices; keep conflicting access ordered.
- Transfers validate source/destination ownership, sizes, dtypes and layout.
  Device and dtype conversion are separate operations; copies are never implicit.
- Sparse views separate integer index storage from values: CSR/CSC have
  offsets, indices, values, dimensions and nonzero count. Validate structure
  at construction and distinguish structural vs numeric mutation.
- Dense/sparse formats need not share one universal matrix interface. Operators
  declare the specific views they consume.

Phase two may add float32, complex128, complex64 and integer indices as
operator-specific support. FreeSPICE should default to float64, with complex128
for AC analysis, never implicit lower-precision conversion.

### Synchronous and asynchronous execution

Execution.Run stays eager and synchronous. Execution.NewStream creates an
ordered queue for asynchronous operations. Native CUDA streams and CPU
software queues provide explicit markers and dependencies. Stream submission
does not guarantee completion; contexts cancel admission or waiting, not
accepted hardware work. Host reads and conflicting cross-stream accesses
require synchronization. The async vector reduction results can stay in
one-element device views, allowing iterative algorithms to compose primitives
without a host scalar readback.

See [stream/README.md](stream/README.md) for APIs, lifetimes and benchmarks.
Graph scheduling, kernel fusion, memory pooling and profiling remain future
optimizations to justify with measurements.

### Resource-heavy operations

Dispatching every scalar addition in a numerical loop is counterproductive.
Dispatch vector/matrix primitives, batched operations and coarse-grained
factorization/solve calls. Resolve once for repeated work when possible.

Not every kernel returns a tensor. For example, sparse factorization should
produce an owned factorization handle with an explicit Close. Use typed
operation contracts for symbolic analysis, numeric factorization/refactor and
solve, so a fixed sparsity pattern can reuse expensive ordering/symbolic work.
Backend-specific factorization storage remains opaque; handles bind to the
same runtime/device as their input. The public solver layer owns convergence,
pivoting policy where applicable, tolerances and numerical diagnostics.

## FreeSPICE execution example

```text
Transient solver (free-spice)
  -> DAE integrator and adaptive stepping (algo/numeric)
     -> Newton iteration (algo/numeric/nonlinear)
        -> circuit residual/Jacobian assembly (free-spice)
        -> sparse linear solver strategy (algo/numeric/linalg)
           -> analyze sparsity pattern (once when structure is stable)
           -> numeric factorization/refactor (per Newton iteration)
           -> triangular solves / residual reductions (compute/ops)
              -> dispatcher -> CPU sparse kernel or accelerator provider
```

Keep circuit stamping, time-dependent device models, convergence decisions,
state rollback and time stepping out of compute. Keep matrices resident across
iterations; never introduce a device transfer on each scalar stamp. For small
circuits and irregular sparse matrices CPU may outperform an accelerator.
Benchmark assembly, transfers, factorization and total solve time before
selecting a hardware backend.

## Implementation roadmap

1. **Portable CPU vertical slice (implemented).** CPU handles, runtime
   ownership, synchronous Run, descriptors, frozen typed dispatch, borrowed
   host views and production vector operations with portable CPU kernels.
   No native dependencies.
2. **Dense and sparse numerical primitives.** Add host matrix adapters, GEMV,
   GEMM, CSR/CSC SpMV and pivoted LU/solve; add complex128 for AC workloads.
   Introduce factorization handles and symbolic/numeric separation when needed.
3. **Memory and acceleration.** Add owned buffers, explicit transfers, device
   allocator contracts, then optional accelerated CPU BLAS and CUDA providers.
   Native builds remain opt-in; default go test ./... requires no accelerator.
4. **Streams, profiling and batching.** Add completion events, safe async buffer
   retention, kernel timing, execution plans, and memory pooling if justified.
5. **Additional backends.** Add ROCm/other providers only against concrete use
   cases and shared conformance tests.

Conformance tests compare each implementation against the portable CPU
reference with documented tolerances, including empty inputs, strided data,
non-finite values, singular systems and aliasing. Benchmark dispatch overhead
and allocations separately from kernel throughput and end-to-end workloads.
Numerical determinism may restrict candidate selection; bitwise equality
across devices is not assumed. Race tests cover registry publication and
independent executions. Use standard-library implementations until native
acceleration demonstrates a benefit.
