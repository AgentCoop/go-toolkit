# CUDA kernel sources and PTX images

CUDA kernel source directories follow the [canonical semantic taxonomy](../../../docs/kernel-taxonomy.md).
The [kernel catalog](../../../docs/kernel-catalog.md) describes the operation
inventory, and [catalog.json](catalog.json) assigns every native entry point
exactly one taxonomy leaf.

## Layout

```text
kernels/
├── sources/
│   ├── generation/       # constant fills and random distributions
│   ├── representation/   # copy, swap, conversion, gather/scatter, diagonal
│   ├── elementwise/      # arithmetic and mathematical functions
│   ├── aggregate/        # reductions, normalization and validation
│   ├── linear/           # dense/sparse products and rank updates
│   ├── solve/            # dense/sparse triangular solves
│   ├── shared/           # common ABI, iteration and triangular helpers
│   ├── vector_module.py  # composition of portable vector ABI entries
│   └── numerical.cu      # composition of CUDA C++ numerical entries
├── modules/              # generated, embedded PTX; not handwritten
│   ├── vector.ptx
│   ├── reduction.ptx
│   ├── reduction_warp.ptx
│   └── numerical.ptx
├── catalog.json
├── generate.py
└── test_generate.py
```

Only families with implemented kernels have directories. The two
composition units select sources and preserve the native entry order;
they do not own computational operations. Shared helpers do not export
independent kernel entry points. In particular, triangular multiplication
and solve share a Level 3 device implementation, but their entry points
belong to `linear/` and `solve/` respectively; diagonal validation
belongs to `aggregate/`.

| Semantic family | Source files (under `sources/`) |
| --- | --- |
| generation | `generation/constant.py`, `generation/random.cuh` |
| representation | `representation/move.py`, `representation/convert.cuh`, `representation/indexed.cuh`, `representation/diagonal.cuh` |
| elementwise | `elementwise/arithmetic.py`, `elementwise/math.cuh` |
| aggregate | `aggregate/reduction_ptx.py`, `aggregate/dotpair.cuh`, `aggregate/normalize.cuh`, `aggregate/validation.py`, `aggregate/level3_validation.cuh` |
| linear | `linear/products.py`, `linear/level3.cuh` |
| solve | `solve/triangular.py`, `solve/sparse_triangular.cuh`, `solve/level3.cuh` |

## Compatibility modules

PTX module names describe compilation and compatibility boundaries, not
semantic kernel categories. A single image can contain multiple families.

| Embedded image (under `modules/`) | Composition | PTX target | Entry points |
| --- | --- | --- | ---: |
| `vector.ptx` | `sources/vector_module.py` | ISA 6.0 / SM 5.0 | 38 |
| `reduction.ptx` | `sources/aggregate/reduction_ptx.py` | ISA 6.0 / SM 5.0 | 19 |
| `reduction_warp.ptx` | Same reduction template, warp variant | ISA 7.0 / SM 6.0 | 19 |
| `numerical.ptx` | `sources/numerical.cu` | ISA 8.8 / SM 5.0 | 72 |

The 148 entries include 19 equivalent symbols across the two reduction
variants, as well as native implementation stages such as validation and
merge kernels. All 129 distinct symbols retain their existing naming,
launch ABI and compatibility requirements.

## Generation and testing

Use the unified generator from the repository root:

```sh
python3 compute/backend/cuda/kernels/generate.py --module vector --module reduction
python3 compute/backend/cuda/kernels/generate.py --module numerical --nvcc /usr/local/cuda/bin/nvcc
python3 scripts/test.py generator
```

Or invoke `go generate ./compute/backend/cuda` with CUDA 12.9 available via
`PATH` or `NVCC`. The portable images do not require a CUDA toolkit for
generation; only the numerical module does.

When adding a kernel:

1. Choose its canonical taxonomy leaf and place its implementation in the
   corresponding semantic family directory.
2. Compose it into a compatible module via the existing assembly entry
   point. Introduce a new module only if required by compatibility or
   loading constraints.
3. Record every new native symbol in `catalog.json` under that leaf, for
   each physical image containing it.
4. Regenerate PTX and run the generator and CUDA test profiles.

The generator stages and validates all requested images before replacement.
Tests check image reproducibility, compatibility guards, semantic source
directory coverage and exclusive catalog coverage. Do not edit compiled
PTX by hand. See the [backend README](../README.md) for runtime requirements.
