# CUDA kernel sources and PTX images

Find kernels by their numerical domain, not by their PTX compatibility
module or their mathematical dependency pattern. The
[computational taxonomy](../../../docs/kernel-taxonomy.md) remains
independent metadata. The [kernel catalog](../../../docs/kernel-catalog.md)
and [catalog.json](catalog.json) link every native entry to a single source
owner and one mathematical taxonomy leaf per physical image.

## Source layout

```text
kernels/
├── sources/
│   ├── blas/
│   │   ├── level1/      # classical vector BLAS and reductions
│   │   ├── level2/      # full, banded and packed matrix-vector BLAS
│   │   └── level3/      # GEMM, SYMM, HEMM, rank-k, TRMM, TRSM
│   ├── sparse/          # CSR SpMV, SpMM, sparse solve, diagonal
│   ├── elementwise/     # generic arithmetic and mathematical transforms
│   ├── reduction/       # sum, ordered extrema, normalization
│   ├── memory/          # constant fill / generic storage operations
│   ├── indexing/        # gather and scatter
│   ├── convert/         # precision conversion
│   ├── random/          # seeded distributions
│   ├── shared/          # cross-domain launch and PTX templates
│   ├── vector_module.py
│   ├── reduction_module.py
│   └── numerical.cu
├── modules/             # generated, embedded PTX; not handwritten
│   ├── vector.ptx
│   ├── reduction.ptx
│   ├── reduction_warp.ptx
│   └── numerical.ptx
├── catalog.json
├── generate.py
└── test_generate.py
```

Only implemented domains have directories. Future kernels can introduce
LAPACK-style dense factorizations/solvers, spectral transforms, scans,
sorting, histograms, tensor algebra, stencil, convolution, interpolation,
graph and geometry domains as needed.

## Domain ownership

| Domain | Operations and stages | Sources under its directory | Native entries |
| --- | --- | --- | ---: |
| `blas/level1` | COPY, SWAP, SCAL, AXPY, DOT, norms, IAMAX, rotations and mixed dot | `move.py`, `updates.py`, `dot.py`, `norms.py`, `dotpair.cuh`, `complete.cuh` | 70 |
| `blas/level2` | Full, banded and packed Level 2 routines and validation | `products.py`, `triangular.py`, `validation.py`, `structured.cuh` | 24 |
| `blas/level3` | GEMM, SYMM, HEMM, SYRK, SYR2K, HERK, HER2K, TRMM, TRSM and validation | `gemm.py`, `products.cuh`, `solve.cuh`, `validation.cuh` | 42 |
| `sparse` | SpMV, SpMM, CSR diagonal, sparse triangular solve | `products.py`, `diagonal.cuh`, `triangular.cuh` | 8 |
| `elementwise` | Add, Sub, Mul, Div, Abs, Sqrt, Exp, Log, Reciprocal, Pow, Clamp | `arithmetic.py`, `math.cuh` | 22 |
| `reduction` | Sum, signed extrema and index merges, normalization | `sum.py`, `extrema.py`, `normalize.cuh` | 18 |
| `memory` | Fill | `fill.py` | 2 |
| `indexing` | Gather, Scatter | `gather_scatter.cuh` | 4 |
| `convert` | FP32/FP64 conversion | `precision.cuh` | 2 |
| `random` | Uniform, Normal | `distributions.cuh` | 4 |
| **Total** | | | **196** |

BLAS operations take ownership over more generic categories: DOT lives in
Level 1 even though its pattern is aggregation, and TRSM belongs to Level 3
even though its pattern is solving. Sparse operations belong to the sparse
domain regardless of their dense counterparts' BLAS level. Triangular
validation and norm finalization live next to their consuming operations.
Extensions are grouped with related BLAS operations without claiming full
standard BLAS coverage. General normalization and signed extrema remain
outside BLAS; norm stages shared by several norms have one Level 1 owner.

The cross-domain `shared/` templates provide launch ABI, strided iteration,
dense output traversal and reduction transport. Shared complex arithmetic and extended BLAS launch ABI live in `shared/blas_abi.cuh`; level-specific triangular helpers remain within their levels. Helpers have no independent native entries.

## Catalog

Version 2 of `catalog.json` contains:

- `modules`: the unchanged per-image mathematical pattern classification.
- `source_owners`: one relative source path per distinct exported symbol
  (paths are relative to `sources/`). The path determines its domain.
- `support_sources`: non-owning ABI and execution templates.
- `composition_sources`: thin image assembly units, which preserve the
  original entry order and do not own entries.

This makes pattern analysis available to graph scheduling and optimization
without imposing that classification on the filesystem.

## Compatibility modules

PTX module names describe compilation and compatibility boundaries, not
numerical domains. A single image can contain multiple domains.

| Embedded image (under `modules/`) | Composition | PTX target | Entry points |
| --- | --- | --- | ---: |
| `vector.ptx` | `sources/vector_module.py` | ISA 6.0 / SM 5.0 | 38 |
| `reduction.ptx` | `sources/reduction_module.py` | ISA 6.0 / SM 5.0 | 19 |
| `reduction_warp.ptx` | Same composition, warp variant | ISA 7.0 / SM 6.0 | 19 |
| `numerical.ptx` | `sources/numerical.cu` | ISA 8.8 / SM 5.0 | 120 |

The 196 entries include 19 equivalent symbols across the two reduction
variants, as well as native implementation stages such as validation and
merge kernels. There are 177 distinct symbols; previously supported symbols keep their launch ABI and compatibility requirements.

## Generation and testing

From the repository root:

```sh
python3 compute/backend/cuda/kernels/generate.py --module vector --module reduction
python3 compute/backend/cuda/kernels/generate.py --module numerical --nvcc /usr/local/cuda/bin/nvcc
python3 scripts/test.py generator
```

Or invoke `go generate ./compute/backend/cuda` with CUDA 12.9 available via
`PATH` or `NVCC`. The portable images do not require a CUDA toolkit for
generation; only the numerical module does.

When adding a kernel:

1. Choose its primary numerical domain (BLAS level, sparse, general
   element-wise, reduction, etc.). Add the implementation there and put
   only genuinely shared helpers in the appropriate support directory.
2. Compose it into a compatible module via the existing assembly entry
   point. Introduce a new module only if required by compatibility or
   loading constraints.
3. Record the source owner and every emitted native symbol's mathematical
   taxonomy leaf for each physical image.
4. Regenerate PTX and run the generator and CUDA test profiles.

Tests verify compatibility guards, byte-identical portable regeneration,
complete/exclusive taxonomy and source ownership, file inventory, and
actual portable emitter provenance. Numerical modules are additionally
verified by rebuilding with NVCC and running native CUDA tests. Do not edit
compiled PTX by hand. See the [backend README](../README.md) for runtime
requirements.
