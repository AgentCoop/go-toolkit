# Compute-backed ordinary differential equations

The native [ode package](../README.md) remains available without importing
the compute runtime. This package provides the second implementation,
using the same method coefficients, explicit integration formulas, implicit
residual formulas, adaptive driver and damped Newton control flow.

| Execution mode | State representation | Linear solver |
| --- | --- | --- |
| ode.Solve | Host float64 slices | Native dense pivoting (default) |
| ode.Solve with NewLinearSolver | Host float64 slices | Compute LAPACK (hybrid) |
| accelerated.Solve | Compute float64 views | Compute LAPACK |

All eleven methods are available on the native compute CPU and NVIDIA CUDA
backends. As in the host solver, adaptive BDF2 is not implemented. CUDA
implicit and adaptive operations use the numerical PTX module; register
the appropriate backend and kernel provider before creating the execution.

## Solve on a selected device

The problem's input and output are borrowed compute views; the synchronous RHS and
optional Jacobian callback must finish all work before returning. Do not
retain or mutate read-only input views. No automatic change of backend is
performed on missing kernels or numerical failure.

Synchronous integration uses typed operations for capability discovery and
preparation; it does not depend on the dispatch registry. Optional fused
weighted norms and finite predicates fall back to composed same-device
operations when no eligible kernel exists. Linear combinations are prepared
for their actual operand bindings and term count; both successful preparations
and unsupported bindings are cached for the solve. Kernel execution errors
are propagated rather than retried.

```go
package main

import (
    "context"
    "fmt"

    "go-toolkit/algo/numeric/ode"
    "go-toolkit/algo/numeric/ode/accelerated"
    "go-toolkit/compute"
    "go-toolkit/compute/backend/cpu"
    "go-toolkit/compute/ops/vector"
    "go-toolkit/compute/view"
)

func main() {
    ctx := context.Background()
    rt, err := compute.New(ctx,
        compute.Options{}.WithBackend(cpu.New()),
        compute.Options{}.WithKernels(cpu.Kernels()))
    if err != nil { panic(err) }
    defer rt.Close()

    devices, err := rt.Devices(ctx)
    if err != nil { panic(err) }
    dev, err := rt.Open(ctx, devices[0].ID)
    if err != nil { panic(err) }
    exec, err := rt.Execution(dev)
    if err != nil { panic(err) }
    initial, err := view.NewVector(dev, []float64{1})
    if err != nil { panic(err) }

    ops := vector.Float64()
    r, err := accelerated.Solve(ctx, exec, accelerated.Problem{
        Start: 0, End: 1, Initial: initial,
        RHS: func(ctx context.Context, e *compute.Execution, t float64,
            y, dy view.Vector[float64]) error {
            // y' = -2*y (same callback works on the GPU).
            if err := ops.Copy(ctx, e, dy, y); err != nil { return err }
            return ops.Scale(ctx, e, dy, -2)
        },
    }, ode.Options{
        Method: ode.RK45, Adaptive: true, FinalOnly: true,
    })
    if r != nil { defer r.Close() }
    if err != nil { panic(err) }
    values, err := r.Download(ctx)
    if err != nil { panic(err) }
    fmt.Println(values[0]) // approximately exp(-2)
}
```

For CUDA, register cuda.New() and cuda.Kernels(), open a compatible CUDA
device and allocate the input with exec.Allocate. Construct a
view.NewBufferVector[float64] over that allocation and explicitly
transfer.Upload the initial slice. Keep the input buffer live during Solve.
The callback above does not change.

An analytic Jacobian callback fills a device-resident n-by-n row-major
matrix of df/dy (not the implicit residual Jacobian). When it is absent,
the finite-difference implementation computes perturbed states, actual
representable differences and columns on the same device. Newton assembles
I - gamma*theta*df/dy and uses lapack.GESV. A LAPACK singularity is mapped to
the native solver's retryable numerical error.

## Asynchronous explicit methods

For a deterministic, side-effect-free device RHS, specify AsyncRHS instead of
RHS. It receives the solver's stream and must enqueue all operations on that
stream. It must completely write dy, tolerate nonfinite trial inputs without
unsafe accesses, and must not read pending data from the host, synchronize,
retain borrowed views, or use another queue. Use RHS for callbacks that need
strict pre-callback validation or have side effects.

```go
p := accelerated.Problem{
    Start: 0, End: 1, Initial: initial,
    AsyncRHS: func(ctx context.Context, s *compute.Stream, t float64,
        y, dy view.Vector[float64]) error {
        if err := ops.CopyAsync(ctx, s, dy, y); err != nil { return err }
        return ops.ScaleAsync(ctx, s, dy, -2)
    },
}
r, err := accelerated.Solve(ctx, exec, p,
    ode.Options{Method: ode.RK45, Adaptive: true, FinalOnly: true})
if r != nil { defer r.Close() }
if err != nil { return err }
```

The solver queues an explicit RK trial on one stream. CUDA combines each
stage and validates its output in one launch. The predicate is sticky across
stage launches; independent RHS predicates detect nonfinite or unwritten
derivatives (buffers are still initialized to NaN). The predicates are
read together after the trial. A failed trial never replaces the accepted
state; submitted work is drained before any buffers are released.

RK23 and RK45 reuse the last stage state as the endpoint and the endpoint
derivative as the first stage of the next accepted step (FSAL). Rejected
trials do not publish their derivative. FunctionEvaluations counts actual
callback invocations. Adaptive methods still use the host controller and
weighted infinity norm. Implicit methods require the synchronous RHS.

This path requires stream-aware combination, validated combination, fill
and finite-reduction kernels. There is no cross-device or silent synchronous
fallback for an unsupported stream provider.

## Storage, history and lifecycle

- Solve copies Initial into an internal contiguous state. Input may be a
  signed-stride or broadcast view and is never modified.
- Intermediate stages, residuals, Jacobians, Newton corrections, tolerance
  vectors and step histories needed by the integration formula are resident.
  The adaptive and nonlinear controllers are host-side. Synchronous NormInf
  reductions and checked LAPACK calls expose scalar control results.
- Result.Y is a compute vector containing the last accepted state.
  On failures after initialization the caller receives the partial result;
  rejected trials do not overwrite it. Validation or allocation errors
  before initialization may return nil.
- Result.Close releases the final state buffer; all other workspace buffers
  are released by Solve, including on failure. Close is idempotent.
  Do not copy Result values or use their views after Close. Close the result
  before closing its compute runtime. Independent calls are safe; synchronize
  access to a particular result, a shared input and any mutable callback state.
- With FinalOnly true and no host Options.Observe, there is no full state
  download. Problem.Observe receives the resident view after each accepted
  step (including the initial state). It is borrowed and valid only until
  return. Result.Download explicitly retrieves a detached copy.
- With FinalOnly false (the native solver's default), accepted states are
  downloaded into independent host States snapshots, with matching Times.
  Options.Observe is also a host observer and requests a snapshot even
  when FinalOnly is true. This is intentionally more expensive on CUDA.
- RHS uses strict synchronous validation. AsyncRHS batches the explicit trial
  with deferred validation; the owner still waits before an accepted state
  is observed. Native CUDA graph capture is not used by the ODE solver.

## Hybrid LAPACK mode

Use the native integration method and callback contract for smaller host
problems or when existing callbacks cannot execute on resident views.

```go
solver, err := accelerated.NewLinearSolver(ctx, exec, len(problem.Initial))
if err != nil { return err }
defer solver.Close()

options.Newton.LinearSolve = solver.Solve
result, err := ode.Solve(ctx, problem, options)
```

NewLinearSolver creates a reusable dimension-specific adapter. CPU LAPACK
wraps the existing host matrix and right-hand side without copying and may
overwrite both. CUDA LAPACK explicitly uploads A and b to reusable buffers,
solves in place, and downloads b on success; the host A is unchanged.
Both obey the host in-place linear solve contract, including disjoint
A/b inputs, and map numerical failure for adaptive retries. Do not reuse
one adapter concurrently. The adapter is unnecessary in accelerated.Solve;
a host Newton.LinearSolve callback is rejected for accelerated implicit
methods.

## Verification and performance

```sh
go test ./algo/numeric/...
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
    go test -count=1 ./algo/numeric/ode/accelerated
go test -race ./algo/numeric/...
go test ./algo/numeric/ode/accelerated -run '^$' \
    -bench '^Benchmark(RK45(Backends|HeatDiffusion|Lorenz|ReactionDiffusion|NBody)|BackwardEulerRobertson)$' -benchmem -benchtime=100ms
```

Tests compare every fixed-step method and all supported adaptive methods
against native solutions on both backends. They also check signed-stride
inputs, backward time, analytic and resident finite-difference Jacobians,
stiff decay, failure rejection, cancellation, buffer ownership and the hybrid
adapter.

Benchmarks compare identical eight-step RK45 solves for exponential growth
and CSR heat diffusion (4, 4096 and 65536 state components), plus Lorenz, Gray–Scott and direct N-body systems of
workload-specific sizes. Robertson compares a three-variable stiff problem
using fixed-step backward Euler with an analytic Jacobian. Timings include
per-solve workspace construction and cleanup.
CUDA setup/upload and final data download are outside the timed interval;
the solver's normal control reductions are included. ComputeCPU and CUDA
measure strict RHS; ComputeCPUAsync and CUDAAsync measure the opt-in stream
contract with FSAL reuse for explicit methods. Robertson does not have
asynchronous benchmark series. Native Go has very
little dispatch cost for small systems. On larger problems compute may
benefit from parallelism and residency, depending on the RHS and hardware.
No universal size-based backend selection or speedup is promised.

Both implicit implementations still assemble a dense Jacobian. Sparse
factorization, native CUDA graph replay, full independent-system integration
kernels, dense output, adaptive BDF2 and general DAE systems remain future work.

For the cross-language PyTorch comparison and visual report, see
[benchmarks/ode](../../../../benchmarks/ode/README.md).
