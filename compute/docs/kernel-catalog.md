# Current kernel catalog

This inventory applies the [canonical taxonomy](kernel-taxonomy.md) to
the current `compute` implementation. A logical operation is classified
once, independently of its rank, dtype, device, synchronous/asynchronous
form, or implementation variant.

**Current scope:** eight primary mathematical/data families are implemented
by native CUDA entries. The public operation packages also expose
host-side representation utilities and wrappers. The other eight taxonomy
families are reserved for future work; they are not implemented merely
because their names appear in the taxonomy.

## Logical operations

The following table covers existing numerical operation families and
their typed wrappers. Public names are retained for compatibility; the
leaf is the canonical classification for discovering and organizing kernels.

| Canonical leaf | Current public operations | Notes |
| --- | --- | --- |
| `generation.constant` | `vector.Fill`, `scalar.Fill`, `linalg.Fill` | Constant initialization; scalar/matrix wrappers reuse vector fill |
| `generation.random` | `random.Uniform`, `random.Normal`, `tensor.DropoutMask` | Seeded random generation |
| `representation.move` | `vector.Copy`, `vector.Swap`, `scalar.Copy`, `linalg.Copy`, `sparse.UpdateValues` | Existing value buffers copied/swapped |
| `representation.layout` | `linalg.TransposeCopy`, `sparse.COOToCSR`, `sparse.CSRToCSC` | Matrix materialization or storage-format conversion; sparse assembly currently host-side |
| `representation.convert` | `convert.Float32ToFloat64`, `Float64ToFloat32`, `Complex64ToComplex128`, `Complex128ToComplex64` | Explicit precision conversion; complex conversion CPU-only |
| `representation.indexed` | `vector.Gather`, `vector.Scatter`, `tensor.Map/MapAdjoint`, `sparse.Diagonal`, `sparse.UpdateValuesAt` | Explicit logical indices; checked gather/scatter are synchronous |
| `representation.transfer` | `transfer.Upload`, `transfer.Download` and async forms | Transport adapter; no separate arithmetic PTX entry |
| `elementwise.arithmetic` | `vector.Add/Sub/Mul/Div`, `AXPY`, `AXPBY`, `Scale`, `AXPYByScalarAsync`, `ScaleByScalarAsync`, `scalar.Add/Sub/Mul/Div`, `linalg.Scale`, `vector.ROT/ROTM/ScaleReal` | Independent arithmetic updates, including resident coefficients; elementwise out-of-place arithmetic |
| `elementwise.math` | `elementwise.Abs/Sqrt/Exp/Log/Reciprocal/Pow/Clamp`, corresponding scalar methods, extended real functions, complex component extraction | Named scalar math transforms over typed views |
| `elementwise.logic` | `elementwise.Equal/NotEqual/Less/Greater/LessEqual/GreaterEqual, IsNaN/IsInf/IsFinite/NonZero, Where, Mask` | Resident int32 masks and conditional selection |
| `aggregate.sum` | `vector.Sum`, `reduction.Sum/CountNonZero/All/Any` | Sum and predicate-count reductions; rank counting is an internal GELSS stage |
| `aggregate.statistics` | `reduction.Mean/Variance/StdDev/RMS/SumSquares/LogSumExp` | Resident statistics, including scaled square accumulation |
| `aggregate.other` | `reduction.Product`, `tensor.Rows/RowsBackward` | Product and fused selectable row reductions and adjoints |
| `aggregate.scan` | `scan.Prefix/Segmented` | Inclusive/exclusive sum, product, min or max |
| `order_query.sort` | `sorting.Sort/Argsort` | Stable ascending/descending merge sort, value or index output |
| `aggregate.dot` | `vector.Dot`, `DotConj`, `DSDOT`, `SDSDOT`, `reduction.DotPair`, `DotBatch` | Scalar, fused, or ordered batched reductions |
| `aggregate.norm` | `vector.Norm1/Norm2/NormInf`, `ASUM`, `reduction.Norm2Batch` | Norm reductions; complex Norm1 differs from classical complex ASUM |
| `aggregate.extrema` | `vector.Min/Max/ArgMin/ArgMax`, `IAMAX` | Signed extrema plus absolute-index IAMAX; reduction.Min/Max give resident values and indices |
| `aggregate.normalize` | `vector.Normalize` | Global norm and same-vector scaling |
| `linear.matvec` | `linalg.GEMV/GEMVEx/GEMVBatch`, `GBMV/SYMV/HEMV/SBMV/HBMV/SPMV/HPMV/TRMV/TBMV/TPMV`, `sparse.SpMV` | General dense and CSR matrix-vector products |
| `linear.matmat` | `linalg.GEMM`, `GEMMEx`, `GEMMBatch`, `SYMM`, `HEMM`, `TRMM`, `sparse.SpMM` | General, structured and sparse matrix products |
| `linear.rank_update` | `linalg.GER/GERC/SYR/HER/SYR2/HER2/SPR/HPR/SPR2/HPR2`, `SYRK`, `SYRKEx`, `SYR2K`, `HERK`, `HER2K` | Outer/rank-k updates; legacy SYRK updates the whole output |
| `solve.triangular` | `linalg.TRSV/TRSVEx/TBSV/TPSV`, `TRSM`, `TRSMEx`, `sparse.TRSV`, `lapack.TRTRS/TRTRI` | Triangular solves and inverse |
| `solve.factorization` | `lapack.GETRF/POTRF/GEQRF/GELQF/GEQP3` | LU, Cholesky and Householder factors |
| `solve.linear_system` | `lapack.GETRS/GESV/GETRI/POTRS/POSV/POTRI/GELS/GELSS` | Factorized solves, inverse, least squares |
| `solve.spectral_problem` | `lapack.SYEV/HEEV/GESVD` | Hermitian eigenproblem and thin SVD |
| `transform.orthogonal` | `lapack.ORGQR/ORGLQ/ORMQR/ORMLQ` and complex aliases | Form and apply orthogonal/unitary Q |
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
[Level 3 README](../ops/linalg/README.md) and [LAPACK README](../ops/lapack/README.md).

## Native CUDA entry point inventory

The checked-in PTX images contain **404 module-local entry points**:

| Primary family | vector.ptx | reduction.ptx | reduction_warp.ptx | numerical.ptx | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| generation | 2 | 0 | 0 | 8 | 10 |
| representation | 4 | 0 | 0 | 16 | 20 |
| elementwise | 18 | 0 | 0 | 81 | 99 |
| aggregate | 2 | 19 | 19 | 73 | 113 |
| order_query | 0 | 0 | 0 | 12 | 12 |
| linear | 10 | 0 | 0 | 48 | 58 |
| solve | 2 | 0 | 0 | 74 | 76 |
| transform | 0 | 0 | 0 | 16 | 16 |
| **Total** | **38** | **19** | **19** | **328** | **404** |

These are physical entry counts, not distinct public operations. In
particular, the two reduction modules implement the same 19 symbols using
different PTX targets and algorithms. There are 385 distinct symbol names
across the four images (404 minus 19 duplicate variant symbols).

The table below lists all native entry families, omitting dtype suffixes
where an entry is instantiated for multiple types. The
[exact JSON catalog](../backend/cuda/kernels/catalog.json) records each
full symbol separately and associates it with exactly one leaf per module.
Reduction portable and warp modules have the identical category assignments.

| Leaf | Portable vector | Portable + warp reductions | Numerical |
| --- | --- | --- | --- |
| generation.constant | fill | — | l1_fill |
| generation.random | — | — | uniform, normal, tensor_dropout_mask |
| representation.move | copy, swap | — | l1_copy, l1_swap |
| representation.convert | — | — | convert_f32_f64, convert_f64_f32 |
| representation.indexed | — | — | gather, scatter, diagonal, tensor_map, tensor_map_adjoint |
| elementwise.arithmetic | add, sub, mul, div, axpy, axpby, axpy_scalar, scale, scale_scalar | — | l1_rotate, l1_axpy, l1_scale, l1_scale_real, l1_axpby, l1_scale_scalar, l1_axpy_scalar, l1_rot_from, l1_rotm_from, ew_arith, ew_unary |
| elementwise.math | — | — | abs, sqrt, exp, log, reciprocal, pow, clamp, ew_real_unary, ew_real_binary, ew_component, l1_rotg, l1_rotmg |
| elementwise.logic | — | — | ew_pred, ew_eq, ew_compare, ew_where, ew_mask_i32 |
| aggregate.sum | — | sum | lap_svd_rank, red_sum, red_count |
| aggregate.statistics | — | — | red_mean, red_stats |
| aggregate.other | — | — | red_product, fused_finite, fused_finite_merge, tensor_rows, tensor_rows_backward |
| aggregate.scan | — | — | prefix_scan |
| order_query.sort | — | — | sort_values, sort_indices |
| aggregate.dot | — | dot | dotpair, l1_dot, l1_dsdot, l1_sdsdot |
| aggregate.norm | — | abs_sum, abs_max, scaled_square, scaled_square_device, norm2_finalize | l1_asum, l1_norm1, l1_norm2, l1_norminf |
| aggregate.extrema | — | minimum, maximum, minimum_merge, maximum_merge | l1_iamax, red_extrema |
| aggregate.normalize | — | — | normalize |
| aggregate.validation | tri_check | — | l3_tri_check |
| linear.matvec | gemv, spmv | — | l2_matvec, l2_trmv |
| linear.matmat | gemm, spmm | — | l3_gemm, l3_gemm_tiled, l3_symm, l3_hemm, l3_trmm |
| linear.rank_update | ger | — | l3_syrk, l3_syr2k, l3_herk, l3_her2k, l2_rank |
| solve.triangular | tri_solve | — | sparse_trsv, l3_trsm, l2_trsv, lap_trtri |
| solve.factorization | — | — | lap_getrf, lap_potrf, lap_geqrf, lap_gelqf, lap_geqp3 |
| solve.linear_system | — | — | lap_getrs, lap_gesv, lap_getri, lap_potrs, lap_posv, lap_potri, lap_gels, lap_svd_lstsq |
| solve.spectral_problem | — | — | lap_heev, lap_gesvd |
| transform.orthogonal | — | — | lap_orgqr, lap_orglq, lap_ormqr, lap_ormlq |

PTX entry points that only perform validation, reduction merges or norm
finalization remain implementation stages. Their leaf reflects their
observable transformation, while the parent operation is respectively a
triangular solve, extrema reduction or norm.

## Numerical domain ownership

Mathematical pattern classification remains the metadata in the preceding
tables. CUDA source files now use conventional numerical domains, with
BLAS levels explicitly separated. Domain totals count physical PTX entries,
including the two reduction variants.

| Numerical domain | Native source directory | Entries | Distinct symbols |
| --- | --- | ---: | ---: |
| BLAS Level 1 | [blas/level1](../backend/cuda/kernels/sources/blas/level1/) | 92 | 81 |
| BLAS Level 2 | [blas/level2](../backend/cuda/kernels/sources/blas/level2/) | 24 | 24 |
| BLAS Level 3 | [blas/level3](../backend/cuda/kernels/sources/blas/level3/) | 46 | 46 |
| LAPACK | [lapack](../backend/cuda/kernels/sources/lapack/) | 81 | 81 |
| Sparse linear algebra | [sparse](../backend/cuda/kernels/sources/sparse/) | 8 | 8 |
| Elementwise | [elementwise](../backend/cuda/kernels/sources/elementwise/) | 61 | 61 |
| General reduction | [reduction](../backend/cuda/kernels/sources/reduction/) | 54 | 46 |
| Prefix scan | [scan](../backend/cuda/kernels/sources/scan/) | 8 | 8 |
| Sorting | [sorting](../backend/cuda/kernels/sources/sorting/) | 12 | 12 |
| Memory | [memory](../backend/cuda/kernels/sources/memory/) | 2 | 2 |
| Indexing | [indexing](../backend/cuda/kernels/sources/indexing/) | 8 | 8 |
| Convert | [convert](../backend/cuda/kernels/sources/convert/) | 2 | 2 |
| Random | [random](../backend/cuda/kernels/sources/random/) | 6 | 6 |
| **Total** | | **404** | **385** |

The source owner includes implementation stages: norm finalization stays
in Level 1; dense triangular validation belongs to Level 2 or Level 3.
Signed extrema and general normalization belong to reduction. Fused
DotPair is placed with Level 1 as a numerical extension, rather than a
claim that it is a standard BLAS routine. SpMV and SpMM belong to sparse
rather than the dense BLAS levels. The exact mapping is in
[catalog.json](../backend/cuda/kernels/catalog.json) under source_owners.

## CPU and CUDA implementation crosswalk

The host Go registration and public package layouts remain unchanged.
The following index maps the mathematical pattern to existing host files
and native numerical domains.

| Pattern | CPU implementation | CUDA host registrations | Native source domains |
| --- | --- | --- | --- |
| generation | cpu/extended.go, cpu/numerical.go | cuda/extended.go, cuda/numerical.go | memory, random |
| representation | cpu/vector.go, cpu/extended.go, cpu/numerical.go | cuda/vector.go, cuda/extended.go, cuda/numerical.go | BLAS L1, convert, indexing, sparse |
| elementwise | cpu/vector.go, cpu/extended.go, cpu/numerical.go, cpu/scalar_async.go, SIMD files | cuda/vector.go, cuda/extended.go, cuda/numerical.go, cuda/elementwise.go | BLAS L1, elementwise |
| aggregate | cpu/blas1.go, cpu/vector.go, cpu/extrema.go, cpu/extended.go, cpu/scalar_async.go, cpu/numerical.go, cpu/lapack_spectral.go, cpu/reduction_core.go, cpu/scan.go | cuda/blas1.go, cuda/reduction.go, cuda/reduction_async.go, cuda/extrema.go, cuda/numerical.go, cuda/lapack.go, cuda/reduction_core.go, cuda/scan.go, triangular validation | BLAS L1/L2/L3, reduction, LAPACK, scan |
| linear | cpu/linalg.go, cpu/level2.go, cpu/level3.go, cpu/sparse.go | cuda/linalg.go, cuda/level2.go, cuda/level3.go, cuda/sparse.go | BLAS L2/L3, sparse |
| solve | cpu/linalg.go, cpu/level2.go, cpu/level3.go, cpu/numerical.go, cpu/lapack_direct.go, cpu/lapack_householder.go, cpu/lapack_spectral.go | cuda/triangular.go, cuda/level2.go, cuda/level3.go, cuda/numerical.go, cuda/lapack.go | BLAS L2/L3, sparse, LAPACK |
| transform | cpu/lapack_householder.go | cuda/lapack.go | LAPACK |
| order_query | cpu/sorting.go | cuda/sorting.go | sorting |

Go paths are relative to [compute/backend](../backend). The crosswalk
excludes registration, dispatch, device and transfer infrastructure.

## Sources versus compatibility modules

The CUDA [source index](../backend/cuda/kernels/README.md) separates
numerical source domains, shared helpers, and thin composition units
from compiled images. Existing PTX compatibility modules remain intact:
vector.ptx contains more than vector arithmetic, while numerical.ptx
spans several domains. Runtime loading and dispatch do not use source
folders. The unified Python generator preserves module identities.

## Further refactoring

Possible subsequent steps without public API or dispatch token churn:

1. Align CPU/CUDA host-side numerical Go files with numerical domains
   where useful, preserving packages and private driver/workspace helpers.
2. Introduce conventional domain-oriented public aliases or packages where
   there is actual implementation. Preserve scalar/vector/matrix
   conveniences and their typed tokens.
3. Extend graph typed command metadata with mathematical pattern and
   resource-access information independently of source directories.
4. Extend LAPACK coverage and add FFT, stencil and other domains when implemented.

## Maintaining the inventory

- Add or update a logical operation in this catalog when introducing a
  new public numerical contract.
- Choose one taxonomy leaf from [kernel-taxonomy.json](kernel-taxonomy.json);
  extend the textual taxonomy and JSON index together if needed.
- Add native entry symbols to the CUDA JSON catalog under the matching
  mathematical leaf for every image and record a unique owner source
  path for each distinct symbol. Internal entry stages also need one leaf
  and owner. Non-exporting helpers are listed separately.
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
