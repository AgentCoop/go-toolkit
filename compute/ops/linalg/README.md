# Dense linear algebra

This package implements typed, device-independent dense matrix operations.
The Level 3 API covers the nine classical BLAS matrix-matrix routine families;
the API is Go-native rather than a binary-compatible Fortran or C BLAS interface.

## BLAS Level 2 coverage

| Storage / operation | Public API |
| --- | --- |
| General dense and banded matrix-vector product | GEMV, GEMVEx, GBMV |
| Symmetric dense, banded, packed product | SYMV, SBMV, SPMV |
| Hermitian dense, banded, packed product | HEMV, HBMV, HPMV |
| Triangular dense, banded, packed multiply | TRMV, TBMV, TPMV |
| Triangular dense, banded, packed solve | TRSV, TRSVEx, TBSV, TPSV |
| General rank-1 updates | GER, GERU, GERC |
| Symmetric / Hermitian rank-1 and rank-2 | SYR, SYR2, HER, HER2 |
| Packed rank-1 and rank-2 | SPR, SPR2, HPR, HPR2 |

All have asynchronous counterparts. Band and packed formats use classical
BLAS column indexing, over arbitrary legal strided views. The native CPU
and CUDA numerical module support the applicable real and complex dtypes;
basic real GEMV, GER and TRSV also have portable CUDA implementations.
Zero coefficients avoid reading unused inputs in matrix products and rank
updates; zero contraction dimensions scale the destination by beta even
when alpha is nonfinite.

## BLAS Level 3 coverage

| Routine | Public API | Operation |
| --- | --- | --- |
| GEMM | `GEMMEx` | `C = α op(A) op(B) + β C` |
| SYMM | `SYMM` | Symmetric matrix multiplication, either side |
| HEMM | `HEMM` | Hermitian matrix multiplication, either side |
| SYRK | `SYRKEx` | Symmetric rank-k update |
| SYR2K | `SYR2K` | Symmetric rank-2k update |
| HERK | `HERK` | Hermitian rank-k update |
| HER2K | `HER2K` | Hermitian rank-2k update |
| TRMM | `TRMM` | In-place triangular matrix multiplication, either side |
| TRSM | `TRSMEx` | In-place triangular matrix solve, either side |

Each routine has a corresponding `Async` method. All nine are registered
for FP32, FP64, complex64 and complex128 on the native Go CPU backend and
on CUDA devices eligible for the numerical PTX 8.8 module (SM 5.0+ and
CUDA Driver API 12.9+). Hermitian routines are also available for real
types, where they reduce to symmetric operations.

The pre-existing `GEMM`, `SYRK`, and `TRSM` retain their signatures and
semantics. `SYRK` updates the entire output, and `TRSM` solves a left-side
system with unit scalar coefficient. Real CUDA TRSM and small legacy GEMM retain the portable PTX path; larger
legacy GEMM can select the numerical tiled implementation. Complex CUDA `GEMM` and `TRSM`
now use the numerical module; consequently the legacy full-output
`SYRK` also works for complex CUDA matrices.

## Operation options

| Type | Fields | Default (zero value) |
| --- | --- | --- |
| `GEMMOptions` | TransA, TransB | NoTrans, NoTrans |
| `SymmetricOptions` | Side, Triangle | Left, Lower |
| `RankOptions` | Triangle, Trans | Lower, NoTrans |
| `TriangularOptions` | Side, Triangle, Trans, Diagonal | Left, Lower, NoTrans, NonUnit |

- `Transpose`: `NoTrans`, `Trans`, `ConjTrans`; real conjugation is a no-op.
- `Side`: `Left`, `Right`.
- `Triangle`: `Lower`, `Upper` refers to the stored matrix, before transpose.
- `Diagonal`: `NonUnit` reads stored diagonal values; `Unit` assumes ones
  and never reads the diagonal storage.

SYMM and HEMM read only the selected half of A and reconstruct the other
half logically (conjugating reflected entries for HEMM). HEMM ignores the
imaginary part of the stored diagonal.

Rank updates write only the selected half of C. They do not mirror the
result, so the unstored half remains untouched. For complex symmetric
operations, `RankOptions.Trans` is NoTrans or Trans; for complex Hermitian
operations it is NoTrans or ConjTrans. HERK uses real alpha and beta;
HER2K uses a scalar of the operation type for alpha and a real beta.
Real coefficients are accepted as float64 and rounded to the component
precision of the matrix. Hermitian output diagonals have zero imaginary
part, including when beta is nonzero and the input diagonal's imaginary
part is unspecified.

## Examples

Using valid matrix views on one execution device:

```go
ops := linalg.Float64()

// C = 2*A*Bᵀ + 0.5*C
err := ops.GEMMEx(ctx, exec, c, a, b, 2, 0.5,
    linalg.GEMMOptions{TransB: linalg.Trans})
```

Asynchronous complex multiplication and Hermitian update:

```go
ops := linalg.Complex128()

// C = Aᴴ * B, then update the lower triangle of H.
err := ops.GEMMExAsync(ctx, stream, c, a, b, 1, 0,
    linalg.GEMMOptions{TransA: linalg.ConjTrans})
// Check err before submitting the next operation.
err = ops.HERKAsync(ctx, stream, h, c, 1, 0,
    linalg.RankOptions{Triangle: linalg.Lower})
// Check err, then wait at a host completion boundary.
err = stream.Synchronize(ctx)
```

For a right-side triangular solve, solve X*op(A) = α*B in place:

```go
err := linalg.Float64().TRSMEx(ctx, exec, b, a, 2,
    linalg.TriangularOptions{
        Side:     linalg.Right,
        Triangle: linalg.Upper,
        Trans:    linalg.Trans,
        Diagonal: linalg.NonUnit,
    })
```

The triangle describes physical A before applying the transpose, so the
example uses the stored upper triangle even though op(A) is lower.

## Validation and numerical behavior

- Views may have arbitrary valid signed row/column strides. Transposes
  change metadata; applying conjugation needs no extra buffer.
- All operands must belong to the same opened execution device. The
  destination must not internally overlap or alias an input, except
  the intentional in-place right-hand side of TRMM/TRSM.
- Dimension and option errors are checked before dispatch. Invalid
  side, transpose, triangle and diagonal selections return errors.
- If alpha is zero, numerical input elements are not read; if beta is zero,
  output input values are not read. A zero inner dimension scales C by beta.
  Valid, correctly shaped views are still required.
- TRSMEx checks every non-unit diagonal before modifying B when alpha is
  nonzero. A zero diagonal returns `ErrSingular`. If alpha is zero,
  B is zeroed without reading A. Singular errors from asynchronous solves
  are observed at a host completion boundary; the underlying stream is
  not transactional and already submitted dependent work is not cancelled.
- Opposite-triangle storage and implicit unit diagonals can contain unused
  or uninitialized values. Hermitian output diagonals are real.

## Backend execution

The public methods normalize transpose and right-side triangular options
through strided views. A typed dispatch operation selects the registered
backend kernel. Both backends implement the same numerical contract.

CPU GEMM accumulates blocks of up to 16 adjacent output columns, reusing
A across those columns; products and rank updates partition independent output
elements, and triangular operations partition independent right-hand sides
when large enough to benefit from the worker policy. CUDA products and rank
updates use grid-stride traversal; triangular multiply/solve uses one lane
per independent right-hand side. Triangular solve submits a diagonal
validation entry followed by the solve in the same queue, and transfers
only a four-byte status to the host. No matrix operand is copied implicitly.

The CUDA numerical image includes 40 Level 3 mathematical entries plus
four diagonal validation entries (one for each dtype). GEMM selects a
16×16 shared-memory tile when all three dimensions are at least 16,
including for complex, transposed and signed-stride views. Smaller problems
retain the simple reference path. These portable algorithms do not imply
Tensor Core, vendor BLAS or architecture-specific peak performance.

## Verification

From the repository root:

```sh
python3 scripts/test.py cpu -p ./compute/...
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 CUDA_CACHE_DISABLE=1 \
    go test -count=1 -run '^TestLevel3Backends$' -v ./compute/backend/cuda
python3 scripts/test.py cuda-jit
```

The Level 3 tests cover all four dtypes, synchronous and asynchronous
execution, transpose modes, triangular orientations/side/diagonal
choices, poisoned unused storage, padding and negative strides, zero
coefficients and empty contraction dimensions, multi-block RHS execution,
singular RHS preservation and legacy GEMM/TRSM compatibility.
