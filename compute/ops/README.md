# Numerical operations

All operation sets use typed dispatch and exact opened-device identity. Views
borrow storage; native buffers must remain live until submitted work finishes.
There are no automatic device changes or host/device operand transfers. A
missing eligible kernel returns an error matching `compute.ErrUnsupportedKernel`
with `errors.Is`. This is the same sentinel as the provider-side
`dispatch.ErrUnsupportedKernel`; numerical algorithms need not import dispatch.

Use typed operation methods to check optional kernel eligibility (for example
`reduction.Float64().SupportsWeightedErrorNorm(ctx, exec, a, b, res, atol, rtol)`)
or prepare the actual operand bindings (for example `PrepareLinearCombination`).
Support checks validate operand metadata without running numerical work.
Only an unsupported capability or preparation miss may be used to select an
explicit same-device composed alternative; do not retry failed executions.
Operation tokens and raw registry resolution are intended for kernel providers
and the operation implementations.

## Kernel classification

The [computational kernel taxonomy](../docs/kernel-taxonomy.md) is the
canonical semantic classification, separate from scalar/vector/matrix
convenience APIs. The [current kernel catalog](../docs/kernel-catalog.md)
maps these operations to mathematical patterns and conventional numerical
source domains (BLAS Level 1/2/3, sparse, reductions, etc.). Public package
names remain unchanged.

## Coverage

| Group | Functions | CPU | CUDA |
| --- | --- | --- | --- |
| scalar | Add, Sub, Mul, Div, Copy, Fill | Real/complex | Real, complex* |
| scalar / elementwise | Abs, Sqrt, Exp, Log, Reciprocal, Pow, Clamp | Real | Real* |
| BLAS | Classical Level 1, 2 and 3 families (including resident rotations) | Applicable real/complex dtypes | Applicable real/complex dtypes* |
| vector | Gather, Scatter, Normalize | Real/complex | Real* |
| reduction | DotPair, DotBatch, Norm2Batch | Real/complex | Real/complex (DotPair*) |
| elementwise | Extended functions, arithmetic, predicates, masks, conditional selection | Real/complex (ordered functions real only) | Same* |
| reduction | Sum, Product, Mean, statistics, counts, resident extrema | Real/complex (extrema and LogSumExp real only) | Same* |
| scan | Inclusive/exclusive and segmented sum/product/min/max | FP32/64, C64/128, I32/64, U32/64 (min/max noncomplex) | Same* |
| sorting | Stable Sort, Argsort | FP32/64, I32/64, U32/64 | Same* |
| linalg | Copy, Scale, Fill, TransposeCopy, GEMVBatch | Real/complex | Real, complex* |
| linalg | GEMMBatch | Real/complex | Real, complex* |
| linalg | GEMMEx, SYMM, HEMM, SYRKEx, SYR2K, HERK, HER2K, TRMM, TRSMEx | Real/complex | Real/complex* |
| lapack | LU, Cholesky, triangular inverse and solve, QR/LQ, pivoted QR | Real/complex | Real/complex* |
| lapack | GELS, GELSS, SYEV/HEEV, GESVD, Q generation/application | Real/complex | Real/complex* |
| sparse | COOToCSR, CSRToCSC | Host | Host assembly + explicit upload |
| sparse | UpdateValues, UpdateValuesAt, Diagonal, TRSV | Real/complex | Real (all except UpdateValues*) |
| convert | FP32 -> FP64, FP64 -> FP32 | Both | Both* |
| convert | Complex64 -> Complex128, Complex128 -> Complex64 | Both | Not registered |
| random | Uniform, Normal | Real | Real* |
| tensor | Indexed Map/MapAdjoint, fused Rows/RowsBackward, DropoutMask | Real | Real* |

Real means FP32/FP64. * means the separate numerical PTX 8.8 module requires
CUDA Driver API 12.9+ and SM 5.0+. The older CUDA module requirements remain
unchanged.

## Scalar operations

Use `view.NewScalar` / `view.NewBufferScalar` or `Vector.AsScalar`. Binary
arithmetic updates the first operand, e.g. `DivAsync(ctx, s, numerator,
denominator)` updates the numerator. The result remains resident. Unary real
transforms accept destination and source. The operations reuse existing
vector or elementwise dispatch and do not read host scalars implicitly.

## Elementwise

`elementwise.Float64().Exp(ctx, exec, dst, src)` and the corresponding
Async methods work with arbitrary signed strided vector views. Exact alias
is permitted. Partial overlap and internally aliased output are rejected.
Pow uses a scalar exponent; Clamp uses scalar lower/upper bounds, rejects
NaN bounds or reversed bounds, and propagates NaN input. Transcendentals
are evaluated as float64 before narrowing to the destination type;
cross-backend bitwise equality is not guaranteed.

For extended arithmetic, logic, comparisons and more real transforms, see
[Elementwise operations](elementwise/README.md).

## Multi-result reductions

`reduction.Float64().DotPairAsync(ctx, s, out, x, y, z)` writes two
unconjugated dot products [dot(x,y), dot(x,z)] to a length-two output.
The result must be disjoint from all inputs. Empty dot pairs produce two
zeros. CPU merges parallel partial pairs; CUDA uses one cooperative block.

DotBatch and Norm2Batch accept slices of typed item structs with resident
ScalarView results. The asynchronous variants enqueue reductions in order.
The synchronous variants create and drain a stream without scalar readback.

The [reduction reference](reduction/README.md) describes resident aggregate
results, NaN handling and statistical semantics.

## Tensor primitives

See [Tensor primitives](tensor/README.md) for indexed transforms, fused row
reduction/normalization, reverse operations and seeded dropout.

## Scans and sorting

See [Scan](scan/README.md) and [Sorting](sorting/README.md) for prefix
aggregation, segmentation, stable merge sort and workspace requirements.

## Dense algebra

See the [dense linear algebra reference](linalg/README.md) for all nine
BLAS Level 3 routine families, explicit structured matrix options,
real/complex support and execution examples.

Matrix Copy, TransposeCopy, Fill and Scale reuse vector kernels:
contiguous matrices flatten to one vector operation, other layouts process
logical rows. Batch structs carry views and per-item alpha/beta. GEMMBatch
and GEMVBatch run ordered individual operations; async variants submit the
same sequence. Batches validate dimensions before submission but are not
transactional; later dispatch or execution errors do not roll back earlier
items. Other callers sharing a stream must coordinate submissions.

## LAPACK

See the [LAPACK reference](lapack/README.md) for dense factorizations,
linear systems, least squares and spectral decompositions, including supported
views, workspace and execution semantics.

## Sparse algebra

COOToCSR creates fresh canonical host arrays, sums repeated coordinates in
stable input order, retains explicit zeros and sorts each row's column
indices. CSRToCSC changes storage order, preserving the logical matrix and
numerical values. Use sparse.Host to adapt a host CSR or upload validated
int32 structure and values via sparse.NewDeviceCSR. Never mutate borrowed
structural arrays.

UpdateValues copies a same-device values vector; UpdateValuesAt uses a
resident int32 vector of existing stored-entry indices. Duplicate updates
use the last input. These methods do not insert new structural entries.

Diagonal returns min(rows,cols) entries, with zeros for absent diagonals.
CSR TRSV uses linalg.Lower/Upper with an optional unit diagonal. Opposite
triangle entries are ignored. Missing or zero non-unit diagonals are checked
before the RHS is mutated. TRSV and indexed operations are deliberately
synchronous; CUDA transfers a small status value, not numerical operands.

## Conversion and random

Explicit conversion example:

```go
err := convert.Float32ToFloat64().ConvertAsync(ctx, s, dst64, src32)
```

Mixed-precision storage may not overlap even if the types differ. Conversion
is ordinary floating-point narrowing/widening. Complex conversion preserves
both components and is CPU-only.

```go
err := random.Float64().UniformAsync(ctx, s, samples, 12345)
err = random.Float64().NormalAsync(ctx, s, samples, 98765)
```

Uniform generates [0,1); Normal generates standard normal values using a
counter-derived SplitMix64 sequence and Box-Muller transform. The seed and
logical index determine each value; the result does not depend on worker
scheduling. Normal samples may differ slightly across backends due to
transcendental implementations. These generators are not cryptographic.

## Validation

```sh
go test ./compute/...
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 CUDA_CACHE_DISABLE=1 \
  go test -count=1 -run '^TestNumerical' ./compute/backend/cuda
```
