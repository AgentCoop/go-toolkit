# Automatic differentiation

General-purpose, first-order automatic differentiation (AD), independent of
machine learning model types. It differentiates the mathematical operations
actually executed by a program rather than approximating their derivatives
with perturbations.

| Package | Implementation |
| --- | --- |
| `forward` | Scalar dual numbers, directional derivatives (JVP), dense Jacobian |
| `reverse` | Scalar tape, reverse accumulation (VJP), gradients |
| `reverse/accelerated` | Resident Float32/64 scalar, matrix and ND-array reverse tape on compute CPU or CUDA |
| `rule` | Shared local scalar derivative formulas |
| `tape` | Append-only derivative DAG with generation-checked IDs and reverse traversal |

```mermaid
flowchart TD
    U[Numerical objective] --> F[Forward dual numbers]
    U --> R[Reverse scalar tape]
    U --> A[Resident reverse tape]
    F --> D[Local derivative rules]
    R --> D
    R --> T[Dependency tape]
    A --> T
    A --> O[Typed compute operations]
    O --> CPU[Compute CPU]
    O --> CUDA[CUDA]
    A --> G[Resident gradients]
    G --> S[Stochastic optimizer]
```

The [compute execution graph](../../../../compute/graph/README.md) schedules
numerical work and memory hazards. It is not a differentiation tape. A
derivative graph records mathematical operands and rules. The accelerated
AD tape uses a private ordered compute stream with no dependency on dispatch,
no automatic device selection, and no backend fallback.

## Forward mode

A dual number carries a value and a tangent. For every operation, the
chain rule propagates the directional derivative. For f: R^n -> R^m, a
single evaluation yields f(x) and J(x)v. A full dense Jacobian requires n
evaluations. `Function` must use dual arithmetic and, when forming a
Jacobian, be deterministic across calls.

```go
f := func(ctx context.Context, x []forward.Dual) ([]forward.Dual, error) {
    return []forward.Dual{forward.Add(forward.Square(x[0]),
        forward.Mul(x[0], x[1]))}, nil
}
values, jvp, err := forward.JVP(ctx, f, []float64{2, 3}, []float64{1, 0})
// values=[10], jvp=[7]
```

## Scalar reverse mode

Record operations in forward order. Reverse traversal visits the output's
ancestors and accumulates the adjoint of each parent. A scalar objective
needs a single reverse traversal regardless of input count. `VJP` supports
multiple output values and seed weights; `Grad` seeds a scalar output with
one. Repeated operands and shared subexpressions accumulate contributions.
Unconnected values and constants return zero. Repeated calls use independent
adjoints. Reset invalidates all prior value IDs; foreign IDs are rejected.

```go
var t reverse.Tape
x, err := t.Variable(2)
if err != nil { return err }
y, err := t.Variable(3)
if err != nil { return err }
z, err := t.Mul(x, y)
if err != nil { return err }
loss, err := t.Square(z)
if err != nil { return err }
grad, err := t.Grad(ctx, loss, x, y) // [36, 24]
```

Both scalar modes implement add, subtract, multiply, divide, negation,
square, exp, log, sqrt, sin, cos, tanh, sigmoid, ReLU, softplus, abs and
constant-exponent power. ReLU and abs use subgradient zero at zero;
power with exponent zero has derivative zero. Dual operations have IEEE
semantics; checked JVP, Jacobian and scalar reverse evaluation reject
nonfinite active derivatives.

## Compute-backed reverse mode

`accelerated.New(ctx, exec)` creates a tape bound to the exact caller-opened
device. Tensors have positive two-dimensional row-major shapes (a scalar
is 1x1). `Input` copies host data explicitly; `Borrow` records a resident
contiguous vector with shape metadata without copying. A false
`requiresGrad` marks a constant. Keep borrowed inputs unchanged and live
until all forward/backward work that uses them has completed.

| Forward operation | Reverse rule, for upstream adjoint G |
| --- | --- |
| Add / Sub | G / ±G |
| Mul / Div | Elementwise product/quotient rule |
| Unary transformations | G multiplied by local derivative |
| Scale | alpha * G |
| AddScalar | G |
| LogSoftmaxRows | G - exp(logsoftmax(X))*rowSum(G) |
| SoftmaxRows | Composed exp(logsoftmax(X)) |
| MatMul (A B) | dA += G B^T, dB += A^T G |
| AddBias (X + row bias) | dX += G, db += sum of rows of G |
| Transpose | dX += G^T |
| Sum / Mean | Broadcast scalar G, divided by element count for Mean |
| SumRows | Broadcast row adjoint to every input row |

```go
t, err := accelerated.New(ctx, exec)
if err != nil { return err }
defer t.Close()
x, err := t.Input(ctx, 2, 1, []float64{1, 2}, false)
if err != nil { return err }
w, err := t.Input(ctx, 1, 1, []float64{3}, true)
if err != nil { return err }
y, err := t.MatMul(ctx, x, w)
if err != nil { return err }
q, err := t.Square(ctx, y)
if err != nil { return err }
loss, err := t.Mean(ctx, q)
if err != nil { return err }
if err := t.Backward(ctx, loss); err != nil { return err }
dw, err := t.Gradient(w) // borrowed resident vector, value [15]
```

Forward operations enqueue on the tape's private stream. `Wait` and
`Value` synchronize; `Values` downloads explicitly. `Backward` (scalar)
or `VJP` (resident upstream gradient) enqueues all adjoints, validates
reachable primals and gradients using resident finite reductions and waits
for completion. Only compact status flags are copied to the host during
backward. `Gradient` returns the borrowed resident gradient, while
`Gradients` explicitly copies it to host. Unreachable or constant nodes
return `ErrNoGradient` rather than allocating zeros. Each backward pass
clears reachable adjoints and reuses allocations; gradients from a previous
pass may be overwritten or invalidated. CopyGradients packs active tensors
into a caller-owned resident flat gradient vector, with disconnected active
tensors contributing zeros. Shared contributions are added,
never overwritten.

The tape is not concurrency-safe. Do not copy it, mutate exposed views,
or modify inputs before their final use. The caller must order dependencies
on other streams. After a successful backward pass, its gradients can be
passed directly to a resident optimizer; do not evaluate that tape again
after updating borrowed parameters. A submission/deferred or numerical
backward error invalidates the tape; Close always drains accepted work
before freeing native storage. The tape supports first-order Float32 and Float64 AD through a single
generic implementation. New keeps the original Float64 API; NewFloat32
selects Float32 storage and typed operations. Higher derivatives, automatic
mixed precision and compiled/captured graph replay are not implemented.

Phase 5 adds Array metadata on top of contiguous Tensor storage:
InputND, AsArray, ReshapeND, PermuteND, BroadcastND, Add/Sub/Mul/DivND,
SumAxisND, MeanAxisND and MatMulND (leading-axis broadcast, rank >= 2).
Array shapes are detached; reshape aliases storage, while permutations and
broadcasts materialize through indexed maps. Reverse CSR plans preserve
deterministic accumulation of repeated reads. Empty dimensions are rejected.
Fused row LogSoftmax, Max, LayerNorm and RMSNorm and their adjoints use
compute/ops/tensor. Max ties select the first index. Dropout records a
seeded resident mask as a constant.

Reset drains the private stream and invalidates every prior Tensor and
borrowed Value/Gradient view. It keeps numeric allocation high-water
buffers, scratch and static remap metadata (bounded approximately 32 MiB).
A broken tape must be closed. Reset is new dynamic recording, not
compiled graph capture. The trainer uses a persistent tape across steps.
StageBlendInto queues nontrainable state updates committed after valid
Backward, or explicitly via CommitState for forward-only training.

## Validation

```sh
go test ./algo/numeric/differentiation/autodiff/...
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
  go test -count=1 -run '^TestPhase3Backends$' ./algo/numeric/differentiation/autodiff
```

Tests check finite-difference and analytic derivatives, shared dependency
accumulation, affine loss gradients, repeated VJPs, invalid inputs,
nonfinite gradients, all optimizer recurrences and end-to-end resident
training. See [measurements](../../../../benchmarks/learning/README.md).
