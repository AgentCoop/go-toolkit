# Current kernel catalog

This inventory applies the [canonical taxonomy](kernel-taxonomy.md) to
the current `compute` implementation. A logical operation is classified
once, independently of its rank, dtype, device, synchronous/asynchronous
form, or implementation variant.

**Current scope:** six primary mathematical/data families are implemented
by native CUDA entries. The public operation packages also expose
host-side representation utilities and wrappers. The other ten taxonomy
families are reserved for future work; they are not implemented merely
because their names appear in the taxonomy.

## Logical operations

The following table covers existing numerical operation families and
their typed wrappers. Public names are retained for compatibility; the
leaf is the canonical classification for discovering and organizing kernels.

| Canonical leaf | Current public operations | Notes |
| --- | --- | --- |
| `generation.constant` | `vector.Fill`, `scalar.Fill`, `linalg.Fill` | Constant initialization; scalar/matrix wrappers reuse vector fill |
| `generation.random` | `random.Uniform`, `random.Normal` | Seeded random generation |
| `representation.move` | `vector.Copy`, `vector.Swap`, `scalar.Copy`, `linalg.Copy`, `sparse.UpdateValues` | Existing value buffers copied/swapped |
| `representation.layout` | `linalg.TransposeCopy`, `sparse.COOToCSR`, `sparse.CSRToCSC` | Matrix materialization or storage-format conversion; sparse assembly currently host-side |
| `representation.convert` | `convert.Float32ToFloat64`, `Float64ToFloat32`, `Complex64ToComplex128`, `Complex128ToComplex64` | Explicit precision conversion; complex conversion CPU-only |
| `representation.indexed` | `vector.Gather`, `vector.Scatter`, `sparse.Diagonal`, `sparse.UpdateValuesAt` | Explicit logical indices; checked gather/scatter are synchronous |
| `representation.transfer` | `transfer.Upload`, `transfer.Download` and async forms | Transport adapter; no separate arithmetic PTX entry |
| `elementwise.arithmetic` | `vector.Add/Sub/Mul/Div`, `AXPY`, `AXPBY`, `Scale`, `AXPYByScalarAsync`, `ScaleByScalarAsync`, `scalar.Add/Sub/Mul/Div`, `linalg.Scale` | Independent arithmetic updates, including resident coefficients |
| `elementwise.math` | `elementwise.Abs/Sqrt/Exp/Log/Reciprocal/Pow/Clamp`, corresponding scalar methods | Named scalar math transforms over typed views |
| `aggregate.sum` | `vector.Sum` | Sum reduction |
| `aggregate.dot` | `vector.Dot`, `DotConj`, `reduction.DotPair`, `DotBatch` | Scalar, fused, or ordered batched reductions |
| `aggregate.norm` | `vector.Norm1/Norm2/NormInf`, `reduction.Norm2Batch` | Norm reductions; complex Norm1 differs from classical complex ASUM |
| `aggregate.extrema` | `vector.Min/Max/ArgMin/ArgMax` | Signed extrema, not absolute-index IAMAX |
| `aggregate.normalize` | `vector.Normalize` | Global norm and same-vector scaling |
| `linear.matvec` | `linalg.GEMV`, `GEMVBatch`, `sparse.SpMV` | General dense and CSR matrix-vector products |
| `linear.matmat` | `linalg.GEMM`, `GEMMEx`, `GEMMBatch`, `SYMM`, `HEMM`, `TRMM`, `sparse.SpMM` | General, structured and sparse matrix products |
| `linear.rank_update` | `linalg.GER`, `SYRK`, `SYRKEx`, `SYR2K`, `HERK`, `HER2K` | Outer/rank-k updates; legacy SYRK updates the whole output |
| `solve.triangular` | `linalg.TRSV`, `TRSM`, `TRSMEx`, `sparse.TRSV` | Triangular solves with checked non-unit diagonals |
| `aggregate.validation` | No standalone public operation | Backend helper for triangular diagonal checks; owner is `solve.triangular` |

For each method, an available `Async` form has the same classification.
`PrepareAXPY`, `PrepareScale` and their Run/Submit forms reuse their
underlying arithmetic contract. Batched GEMM/GEMV, DotBatch and Norm2Batch
are ordered compositions, not new mathematical operation families.
`view.Matrix.Transpose()`, view slicing, device ownership and CSR view
constructors are metadata/storage management, not additional logical kernels.
Typed constructors, Float64 legacy helpers and dispatch tokens are not new
families.

The per-backend type availability is documented in the
[operations README](../ops/README.md) and
[Level 3 README](../ops/linalg/README.md).

## Native CUDA entry point inventory

The checked-in PTX images contain **148 module-local entry points**:

| Primary family | vector.ptx | reduction.ptx | reduction_warp.ptx | numerical.ptx | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| generation | 2 | 0 | 0 | 4 | 6 |
| representation | 4 | 0 | 0 | 8 | 12 |
| elementwise | 18 | 0 | 0 | 14 | 32 |
| aggregate | 2 | 19 | 19 | 8 | 48 |
| linear | 10 | 0 | 0 | 32 | 42 |
| solve | 2 | 0 | 0 | 6 | 8 |
| **Total** | **38** | **19** | **19** | **72** | **148** |

These are physical entry counts, not distinct public operations. In
particular, the two reduction modules implement the same 19 symbols using
different PTX targets and algorithms. There are 129 distinct symbol names
across the four images (148 minus 19 duplicate variant symbols).

The table below lists all native entry families, omitting dtype suffixes
where an entry is instantiated for multiple types. The
[exact JSON catalog](../backend/cuda/kernels/catalog.json) records each
full symbol separately and associates it with exactly one leaf per module.
Reduction portable and warp modules have the identical category assignments.

| Leaf | Portable vector | Portable + warp reductions | Numerical |
| --- | --- | --- | --- |
| generation.constant | fill | — | — |
| generation.random | — | — | uniform, normal |
| representation.move | copy, swap | — | — |
| representation.convert | — | — | convert_f32_f64, convert_f64_f32 |
| representation.indexed | — | — | gather, scatter, diagonal |
| elementwise.arithmetic | add, sub, mul, div, axpy, axpby, axpy_scalar, scale, scale_scalar | — | — |
| elementwise.math | — | — | abs, sqrt, exp, log, reciprocal, pow, clamp |
| aggregate.sum | — | sum | — |
| aggregate.dot | — | dot | dotpair |
| aggregate.norm | — | abs_sum, abs_max, scaled_square, scaled_square_device, norm2_finalize | — |
| aggregate.extrema | — | minimum, maximum, minimum_merge, maximum_merge | — |
| aggregate.normalize | — | — | normalize |
| aggregate.validation | tri_check | — | l3_tri_check |
| linear.matvec | gemv, spmv | — | — |
| linear.matmat | gemm, spmm | — | l3_gemm, l3_symm, l3_hemm, l3_trmm |
| linear.rank_update | ger | — | l3_syrk, l3_syr2k, l3_herk, l3_her2k |
| solve.triangular | tri_solve | — | sparse_trsv, l3_trsm |

PTX entry points that only perform validation, reduction merges or norm
finalization remain implementation stages. Their leaf reflects their
observable transformation, while the parent operation is respectively a
triangular solve, extrema reduction or norm.

## CPU and CUDA implementation crosswalk

CUDA native source code now follows the implemented taxonomy families,
while the Go registration and public package layouts remain unchanged.

| Family | Native CPU implementation | CUDA host registrations and native source directory |
| --- | --- | --- |
| generation | `cpu/extended.go` (fill), `cpu/numerical.go` (random) | `cuda/extended.go`, `cuda/numerical.go`; [generation](../backend/cuda/kernels/sources/generation/) |
| representation | `cpu/vector.go`, `cpu/extended.go`, `cpu/numerical.go`; host sparse assembly in ops | `cuda/vector.go`, `cuda/extended.go`, `cuda/numerical.go`; [representation](../backend/cuda/kernels/sources/representation/) |
| elementwise | `cpu/vector.go`, `cpu/extended.go`, `cpu/numerical.go`, `cpu/scalar_async.go`, SIMD files | `cuda/vector.go`, `cuda/extended.go`, `cuda/numerical.go`; [elementwise](../backend/cuda/kernels/sources/elementwise/) |
| aggregate | `cpu/vector.go`, `cpu/extrema.go`, `cpu/extended.go`, `cpu/scalar_async.go`, `cpu/numerical.go` | `cuda/reduction.go`, `cuda/reduction_async.go`, `cuda/extrema.go`, `cuda/numerical.go`, triangular validation; [aggregate](../backend/cuda/kernels/sources/aggregate/) |
| linear | `cpu/linalg.go`, `cpu/level3.go`, `cpu/sparse.go` | `cuda/linalg.go`, `cuda/level3.go`, `cuda/sparse.go`; [linear](../backend/cuda/kernels/sources/linear/) |
| solve | `cpu/linalg.go`, `cpu/level3.go`, `cpu/numerical.go` | `cuda/triangular.go`, `cuda/level3.go`, `cuda/numerical.go`; [solve](../backend/cuda/kernels/sources/solve/) |

Go file paths are relative to [compute/backend](../backend). The crosswalk
excludes generic registration, dispatch, device and transfer infrastructure.

## Semantic sources versus module boundaries

The CUDA [kernel directory](../backend/cuda/kernels/README.md) now
separates semantic sources from compiled images. All source files belong
to one of the six implemented families, except the shared ABI/device
helpers and the thin composition units.

The existing PTX compatibility modules remain intact: `vector.ptx` contains
more than vector arithmetic, while `numerical.ptx` spans all six families.
Each module resides under `kernels/modules/` and is regenerated by the
unified Python generator.

## Further refactoring

The native source refactoring is complete. Possible subsequent steps,
without public API or dispatch token churn:

1. Split CPU and CUDA Go registrations into semantic files (generation,
   representation, elementwise, aggregate, linear, solve), preserving the
   existing Go packages and private driver/workspace helpers.
2. Add canonical public family packages or aliases incrementally, only
   where there is an implemented operation. Keep current scalar/vector/
   matrix conveniences as compatibility wrappers.
3. Add machine-readable semantic metadata to logical dispatch/catalog
   entries once the API is stable. A backend implementation should refer
   to one operation identity rather than independently defining another
   for every architecture.
4. Introduce new families such as scan, sorting, FFT, stencil,
   factorization and graph only when their actual operations are added.

No runtime dispatch or module loading should depend on semantic folder
names. A physical PTX module may contain multiple logical families because
its purpose is compatibility, compilation and loading.

## Maintaining the inventory

- Add or update a logical operation in this catalog when introducing a
  new public numerical contract.
- Choose one taxonomy leaf from [kernel-taxonomy.json](kernel-taxonomy.json);
  extend the textual taxonomy and JSON index together if needed.
- Add native entry symbols to the CUDA JSON catalog under the matching
  leaf for each image that contains them. Dtype or target specialization
  is not a new primary family. Helpers must also have one leaf.
- Regenerate PTX through the existing Python generator, then run:

```sh
python3 scripts/test.py generator
```

The test verifies that every generated PTX entry point is cataloged once
per module, that catalog entries actually exist, that leaf identifiers
exist in the taxonomy, and that identical symbols across compatible
module variants have consistent classifications. It also checks that
the machine-readable taxonomy family/leaf order matches the documented
taxonomy.

This is inventory validation, not an assertion that arbitrary numerical
semantics can be inferred from native symbol names.
