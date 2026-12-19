# Computational kernel taxonomy

This is the canonical semantic classification for numerical and general
computational kernels in `compute`. It is independent of CPU, GPU,
accelerator, programming language, physical memory, storage layout and
launch mechanism.

The taxonomy describes **what the operation guarantees**, not how its
implementation happens to compute that result.

## 1. Scope and classification unit

A logical kernel is a declared, optimizable operation with input/output
representations, a mathematical or algorithmic contract, and defined
mutation, aliasing and error semantics. Examples include AXPY, GEMM, SpMV,
FFT, scan, sorting, a stencil, a graph step and a factorization.

A logical kernel may require several physical kernel launches. Conversely,
one physical launch may fuse several logical operations. CPU functions,
SIMD implementations, CUDA symbols and other accelerator kernels are
implementations of contracts, not new semantic categories.

The following are separate concepts:

| Concept | Examples | Classification |
| --- | --- | --- |
| Logical operation | GEMM, Dot, FFT, scan | Exactly one primary family and leaf |
| Implementation | Go loop, AVX-512, PTX, Tensor Core, vendor BLAS | Same category; implementation metadata |
| Physical entry | Dot partial, merge, triangular diagonal check | Its own observable sub-contract; record its owning operation separately |
| Wrapper/composition | Async method, prepared operation, ordered batch | Same category as the underlying operation, unless it defines a new contract |
| Runtime infrastructure | Allocation, dispatch, stream, event, synchronization | Not computational kernels; documented separately |
| Explicit data movement | Copy, gather, DMA upload/download | Representation family; transport is infrastructure-backed rather than necessarily a launched compute kernel |

A fixed list of mathematical motifs cannot be objectively disjoint for all
possible programs: FFT can be written as matrix multiplication, a stencil as
SpMV, and a reduction as a loop. The taxonomy therefore defines a **MECE
partition by declared contract**, with an ordered classifier and a residual
family. It does not claim that every possible implementation has a unique
intrinsic mathematical decomposition.

## 2. First-match classifier

For an operation's documented contract, select the **first** matching
family below. Within that family select the first suitable named
subfamily in Section 3, or `other` if none matches. Select exactly one
primary leaf, e.g. `linear.matmat`. Do not select multiple primary families.
If no rule matches, use `custom.other` and document why a new class is
needed. The residual is necessary for genuine exhaustiveness over future
and arbitrary kernels.

The order is a classification convention, not a performance ranking.

| Order | Family ID | Contract predicate |
| --- | --- | --- |
| 1 | `generation` | Produce new values, sequences or samples from explicit parameters, seed/state or a sampling law, rather than transform an existing collection. |
| 2 | `representation` | Primarily transport, copy, rearrange, explicitly index, convert or encode a representation of values. Excludes data-dependent filtering, mathematical basis transforms and cryptographic contracts. |
| 3 | `symbolic` | Implement a formal language, symbolic object, cryptographic protocol, bit-oriented algorithm or exact discrete algebra contract beyond ordinary scalar arithmetic. |
| 4 | `transform` | Apply an explicitly specified structured basis, spectral, integral or algebraic transform or its inverse. A generic matrix multiply is not a transform contract. |
| 5 | `neighborhood` | Compute using a declared spatial, grid, signal or mesh neighborhood, discretization or convolution operator. |
| 6 | `geometry` | Compute explicit geometric relationships, metric/spatial queries or particle interactions. Does not include generic value sorting or a grid/mesh stencil. |
| 7 | `graph` | Compute on an explicit abstract graph's vertices, edges or topology. A generic sparse matrix operation is not graph-specific. |
| 8 | `solve` | Compute a decomposition, algebraic spectrum, or solution of a declared algebraic equation/system. Excludes basis transforms, graph problems and time-evolution contracts. |
| 9 | `optimization` | Search for a feasible or optimal solution, assignment, or infer a distribution/latent state under an objective, constraints or probabilistic model. |
| 10 | `recurrence` | Evaluate a sequential/stateful recurrence, specified state evolution, dynamic-programming table or finite-state machine. Generic associative prefix scans belong to aggregation instead. |
| 11 | `linear` | Apply an explicit multi-index linear/bilinear operator, tensor contraction or outer/rank update. Standalone scalar dot products and grouped scalar statistics belong to aggregation. |
| 12 | `aggregate` | Combine elements within groups, compute statistics, scans or keyed reductions, validate a collective predicate, or apply group statistics back to those elements. |
| 13 | `order_query` | Order or search collections, select/filter records based on values, build a query index, perform joins or set operations. A declared scalar extremum/index statistic is aggregation. |
| 14 | `elementwise` | Apply an independent function per logical element or record using aligned/broadcast inputs, without dependence on other output elements. |
| 15 | `compound` | Define a distinct, explicit multi-stage contract spanning multiple families that does not match an earlier semantic rule. Ordinary fusion alone is not sufficient. |
| 16 | `custom` | Any remaining self-contained computational contract. |

For a public operation with options or different shapes, classification is
fixed by the operation contract, not by the shape observed at runtime. A
GEMM of size 1×1 does not become an elementwise operation.

## 3. Comprehensive family catalog

The lists below are ordered subfamily choices and illustrative operation
names. Each family also has an implicit `other` leaf for an unforeseen
subfamily, so the leaf classification remains exhaustive. If two predicates
seem possible, apply the first-match family order and the first matching
subfamily in that family. Use the most specific declared contract, not
hidden implementation steps.

### 3.1 Generation — `generation`

| Leaf | Operations |
| --- | --- |
| constant | Zero, one, fill, identity matrix initialization |
| sequence | Iota, arange, linspace, index/grid generation |
| random | Uniform, normal, Bernoulli, Poisson, quasi-random sequences, seeded sampling, categorical draws |
| procedural | Analytically generated fields, procedural noise, synthetic test data |

A random sample primitive is generation; fitting a statistical distribution
is inference. A seeded RNG is not a memory transfer.

### 3.2 Representation and data movement — `representation`

| Leaf | Operations |
| --- | --- |
| transfer | Explicit host/device or peer transport and copies between memory domains |
| codec | Serialization, packing/unpacking, lossless/lossy compression and decompression; encode/decode representations |
| layout | Materialized transpose, reshape/permute/concatenate, dense/sparse storage conversion, COO→CSR, CSR→CSC, tile packing |
| convert | FP32/FP64 and integer conversions, complex precision change, quantize/dequantize, endian conversion |
| indexed | Gather, scatter/overwrite, slice copy, diagonal extraction, indexed value updates, explicit permutation |
| move | Contiguous or strided copy, swap, same-layout buffer assignment |

Pure metadata-only view creation, transpose and reshape are not physical
kernels. In-place scatter with a specified combining reduction is
`aggregate.keyed`, not overwrite scatter. COO canonicalization is still
representation when the declared result is the same logical sparse matrix
with duplicate coordinates combined; the internal aggregation is a stage.

### 3.3 Symbolic, discrete and bit-oriented computation — `symbolic`

| Leaf | Operations |
| --- | --- |
| crypto | Cryptographic hash, encryption/decryption, signature primitives, checksums and CRC |
| parse | Tokenization, parsing, pattern matching, string alignment when defined as a text contract, encoding validation |
| exact | Multiprecision arithmetic, modular arithmetic, finite-field scalar/polynomial routines |
| rewrite | Symbolic expression simplification, substitution, algebraic rewriting |
| logic | Boolean circuit evaluation, bitset-specific algorithms, rule evaluation |

Independent fixed-width bitwise AND/XOR, comparisons and shifts are
elementwise unless the API exposes a specialized symbolic/bit contract.
An NTT is classified as a transform, not scalar modular arithmetic.

### 3.4 Structured transforms — `transform`

| Leaf | Operations |
| --- | --- |
| spectral | FFT/IFFT, real FFT, DFT, NUFFT, DCT/DST, Hartley, Walsh–Hadamard |
| wavelet | DWT/IDWT, wavelet packets, continuous wavelet transform |
| finite_field | Number-theoretic transform and inverse NTT |
| integral | Discrete Laplace, Z, Radon and related explicitly defined integral transforms |
| orthogonal | Other structured basis transforms, spherical harmonic transform |

A transform contract remains here if implemented by GEMM, a fast butterfly,
or specialized accelerator. A generic eigensolver belongs to solve.

### 3.5 Local neighborhoods and discretization — `neighborhood`

| Leaf | Operations |
| --- | --- |
| convolution | Direct/FFT-based convolution, correlation, FIR filtering, separable filtering |
| stencil | Finite-difference Laplacian, gradient/divergence/curl, Jacobi stencil, local PDE update |
| mesh | Finite-volume flux, finite-element local assembly, unstructured-grid operators |
| resample | Interpolation on grids, resampling, resize/warp with interpolation weights |
| pool_morph | Local pooling, morphological erosion/dilation, neighborhood statistics |

The contract specifies geometric/local connectivity, not an arbitrary
stored matrix. A stencil expressed by a sparse matrix is still a stencil
at its public API; the generic SpMV implementation has its own category.

### 3.6 Geometry, spatial relationships and interactions — `geometry`

| Leaf | Operations |
| --- | --- |
| interaction | N-body forces, particle pair interactions, molecular pair potentials, fast multipole interactions |
| distance | Pairwise distances, distance fields, point-to-segment/surface distances |
| intersection | Ray/primitive intersection, collisions, geometric predicates, visibility |
| spatial_query | Nearest neighbors, range queries, spatial lookup, neighbor lists |
| spatial_build | BVH, spatial hash/grid, spatial tree construction, geometric binning |

The family depends on explicit geometry or a metric. A generic keyed
histogram is aggregation, not spatial binning.

### 3.7 Graph topology — `graph`

| Leaf | Operations |
| --- | --- |
| traversal | BFS, DFS, frontier expansion, neighbor enumeration |
| paths | Shortest paths, reachability, all-pairs paths |
| connectivity | Connected components, SCC, union-find on graph connectivity |
| ranking | PageRank and graph centrality |
| message | Explicit graph-edge message passing, graph-specific aggregators |
| matching | Matching, graph cut, flow and spanning tree |
| topology_update | Edge/vertex insertion, graph subgraph extraction and graph-specific construction |

Graph adjacency may be represented as CSR, but representation is a storage
metadata field rather than a second primary family. A graph algorithm
calling SpMV uses one graph operation and one separate linear kernel.

### 3.8 Factorizations, algebraic solves and decompositions — `solve`

| Leaf | Operations |
| --- | --- |
| factorization | LU, Cholesky, QR, LDLᵀ/LDLᴴ, ILU, incomplete Cholesky, matrix decompositions |
| spectral_problem | Eigenvalues/eigenvectors, SVD, generalized eigenproblem, Schur decomposition |
| triangular | TRSV, TRSM, TBSV/TPSV, sparse triangular solve |
| linear_system | General dense/sparse solve, CG, BiCGSTAB, GMRES, least-squares solve |
| nonlinear | Nonlinear system solve, root finding, Newton iteration solving an equation |

An iterative solver is often a higher-level algorithm orchestrating
primitives; it is only a compute kernel in this catalog if offered as a
self-contained dispatched operation. Its constituent GEMM, dot, etc. retain
their own categories.

### 3.9 Optimization, search over solutions and inference — `optimization`

| Leaf | Operations |
| --- | --- |
| inference | Probabilistic posterior inference, Bayesian update, MCMC inference step, probabilistic model fitting |
| constraint | SAT/SMT, constraint propagation, LP/MILP feasibility |
| discrete | Branch and bound, backtracking search, combinatorial optimization |
| continuous | Objective minimization, constrained optimization, line search, trust-region solve |
| search | Heuristic search over candidate solutions, population optimization |

A pointwise optimizer update such as one Adam parameter step can be an
elementwise operation if the contract is only a local state update; a
self-contained objective optimizer belongs here. Generic binary search in
an ordered array belongs to `order_query.search` instead.

### 3.10 Recurrence and evolution — `recurrence`

| Leaf | Operations |
| --- | --- |
| state_machine | DFA or finite-state transition/evaluation |
| dynamic_programming | DP table updates, recurrence tableaux, edit-distance matrix, sequence DP |
| time_step | Explicit/implicit ODE/SDE integration step, time evolution, state transition |
| recurrent_filter | IIR filter, recursive smoothing/filtering |
| sequence | General recurrence evaluation, autoregressive history update |

Associative prefix accumulation is `aggregate.scan`. A recurrence
implemented via a parallel scan still belongs here if the public contract
is state evolution rather than a generic scan.

### 3.11 Linear/multilinear algebra and contractions — `linear`

| Leaf | Operations |
| --- | --- |
| rank_update | Outer product, GER, SYR/HER, SYRK/HERK, SYR2K/HER2K |
| matvec | GEMV, SYMV/HEMV, TRMV, GBMV, SpMV |
| matmat | GEMM, SYMM/HEMM, TRMM, SpMM, sparse-sparse matrix product, batched products |
| tensor | General tensor contraction, einsum with explicit contraction/free axes, matricized tensor multiplication, tensor outer products |

Dense, sparse, triangular, symmetric, Hermitian, banded, packed and
block-sparse are layout/structure attributes, not competing classifications.
The declared operator determines the leaf: a low-rank update and a GEMM
can produce the same result but promise different semantics. A dot
product contracted to a standalone scalar statistic is `aggregate.dot`.

### 3.12 Aggregation, statistics and collective dependence — `aggregate`

| Leaf | Operations |
| --- | --- |
| validation | All/any predicate, bounds or diagonal validity check, status reduction |
| extrema | Min/max, ArgMin/ArgMax, absolute extrema, index of extremum |
| norm | Norm1/2/Inf, ASUM, sum of squares, scaled norm accumulation/finalization |
| dot | DOT/DOTU/DOTC, fused dot pair, batched scalar dot |
| sum | Sum/product/count/logical reductions |
| statistics | Mean, variance, moments, covariance calculated as grouped statistics, log-sum-exp, Monte Carlo estimators, weighted quadrature |
| keyed | Histogram, group-by reduction, scatter-add, segmented or sparse keyed accumulation |
| scan | Inclusive/exclusive prefix scan, segmented scan, prefix sums |
| normalize | Normalize, softmax, standardization, layer/batch normalization as group-statistic-and-apply |

A reduction helper that computes only partial aggregates or finalizes the
result remains in the same leaf; its `stage` attribute identifies the phase.
An ArgMax index statistic is not a sort, and a generic scatter overwrite is
not a reduction.

### 3.13 Ordering, selection and collection queries — `order_query`

| Leaf | Operations |
| --- | --- |
| sort | Key/value sort, argsort, stable sort, radix/merge sort |
| select | Top-k, nth-element, rank/quantile selection, partition |
| filter | Data-dependent filter, stream compaction, deduplication |
| search | Membership, lower/upper bound, binary search, lookup by key |
| join | Relational join, grouping without reducing, record matching |
| set | Union, intersection, difference, set membership across collections |
| index | Data-derived search index, hash table, inverted index construction |

A top-k contract remains selection even for k=1; a scalar ArgMax contract is
aggregation. Gather from an externally supplied index vector is representation.

### 3.14 Independent element/record mappings — `elementwise`

| Leaf | Operations |
| --- | --- |
| arithmetic | Add/Sub/Mul/Div, scale, AXPY/AXPBY, multiply-add, fused local arithmetic |
| math | Named scalar math functions: abs, sqrt, reciprocal, exp, log, pow, sin/cos, clamp, special functions |
| logic | Boolean/bitwise operations, masks, comparisons, conditional selection |
| map | General independent user-defined element/record transformation |

A scalar is a length-one logical data domain. Tensor rank and broadcasting
do not by themselves change the family. Value conversion belongs to
representation.

### 3.15 Explicit multi-stage contracts — `compound`

| Leaf | Operations |
| --- | --- |
| attention | An attention block producing normalized weighted combinations from queries/keys/values |
| fused_pipeline | Public multi-stage contract spanning otherwise unrelated families |
| other | Another specified composite not covered by an earlier family |

Use this only when the operation exposes a new meaningful multi-stage
contract. An FFT-based convolution is neighborhood, GEMM with a fused
pointwise epilogue is still linear if registered as a GEMM variant, and
softmax remains aggregation. A compound operation may list its component
families as metadata without having multiple primary classifications.

### 3.16 Residual — `custom`

Use `custom.other` for a new contract that genuinely fails all prior
rules. Record its input/output semantics and why the existing families do
not apply. Review repeated custom operations for a new named subfamily.
This class ensures exhaustiveness without pretending a finite list of
historical workloads covers every possible program.

## 4. Ambiguity resolution and examples

| Operation and alternate implementation | Primary leaf | Why |
| --- | --- | --- |
| GEMM via SIMD, tiled CUDA or vendor BLAS | `linear.matmat` | Same matrix-product contract |
| CSR SpMV using a GPU warp | `linear.matvec` | Sparse layout and warp are attributes |
| FFT via butterflies or dense multiplication | `transform.spectral` | Explicit Fourier basis contract |
| Convolution implemented using FFT | `neighborhood.convolution` | The output is convolution, not Fourier coefficients |
| Five-point Laplacian expressed as SpMV | `neighborhood.stencil` | Discretization contract; underlying SpMV is separately linear |
| PageRank using SpMV | `graph.ranking` | Explicit graph algorithm |
| DOT on FP64/complex128, sync/async | `aggregate.dot` | One scalar statistic per group |
| GEMV with a single logical output | `linear.matvec` | Classification does not depend on observed shape |
| AXPY (BLAS Level 1) | `elementwise.arithmetic` | Independent output elements |
| ArgMax / top-k | `aggregate.extrema` / `order_query.select` | Scalar statistic versus selected collection |
| Indexed scatter / scatter-add | `representation.indexed` / `aggregate.keyed` | Overwrite versus grouped combine |
| QR using GEMM and TRSM | `solve.factorization` | The decomposition is the public contract |
| Normalize / softmax | `aggregate.normalize` | Group statistic determines output |
| Adam per-parameter update / complete optimization | `elementwise.arithmetic` / `optimization.continuous` | Local update versus objective solution |
| Attention block | `compound.attention` | Distinct multi-stage contract |
| Explicit host upload / CUDA stream wait | `representation.transfer` / infrastructure | Data movement versus runtime control |

A mathematical identity or particular lowering never changes the
classification of the declared operation.

## 5. Orthogonal classification metadata

The primary taxonomy is intentionally separate from independent dimensions
that should be recorded with each operation or implementation.

| Axis | Examples |
| --- | --- |
| Numeric type | bool, integer, fixed-point, FP16/BF16, FP32/64, complex, arbitrary precision; accumulation type |
| Operand shape/rank | scalar, vector, matrix, N-D tensor, batches, ragged, variable-sized records |
| Structure/layout | contiguous, strided, tiled, dense, CSR/CSC/COO/BSR, triangular, symmetric, Hermitian, packed, banded, graph adjacency |
| Standard/interface | BLAS L1/L2/L3, LAPACK-style, sparse extension, custom |
| Dependency/dataflow | pointwise, gather, overwrite scatter, associative reduction, scan, contraction, local stencil, irregular graph, sequential recurrence |
| Parallel decomposition | serial, SIMD lanes, threads, warp/block, tiled workgroups, distributed collectives, wavefront |
| Backend/ISA | native Go, AVX2/AVX-512, CUDA/PTX/SM, ROCm, FPGA, vendor library |
| Execution | synchronous, asynchronous, batch, prepared, graph-captured |
| Numeric contract | exact/approximate, precision/accumulator, NaN/Inf behavior, deterministic or nondeterministic |
| Memory contract | in-place/out-of-place, alias policy, resident/transfer, read/write set, scratch and temporary allocation |
| Physical stage | complete, partial, validation, merge, finalize, transpose/pack, epilogue |
| Performance traits | arithmetic intensity, data reuse, memory bandwidth, latency, divergence, occupancy |
| Application tags | signal processing, simulation, ML, analytics, cryptography, optimization |

These dimensions are multi-valued where appropriate and should not be used
as directory-level peers of the primary family. For example, BLAS Level 1
spans generation-independent elementwise updates, representation and
aggregation; Level 2 and 3 span linear operations and algebraic solves.
Batching is a property of a kernel, not a family.

## 6. Repository organization

The current public APIs use scalar/vector/matrix/sparse-oriented namespaces,
while backend implementation files group both semantic functions and PTX
compatibility modules. Those are different classification axes. Preserve
existing public compatibility during migration.

Suggested target layout (new packages are a proposal, not current
implementation):

```text
compute/
├── ops/
│   ├── generation/       # constant, sequence, random
│   ├── representation/   # move, indexed, convert, layout
│   ├── elementwise/      # arithmetic, math, logic
│   ├── aggregate/        # sum, dot, norms, extrema, scan, normalize
│   ├── order_query/      # sort, search, selection
│   ├── linear/           # matvec, matmat, rank_update, tensor
│   ├── solve/            # triangular, factorization, equations
│   ├── transform/
│   ├── neighborhood/
│   ├── geometry/
│   ├── graph/
│   ├── recurrence/
│   ├── optimization/
│   ├── symbolic/
│   └── compound/         # add custom only as needed
├── backend/
│   ├── cpu/             # backend infrastructure + per-family Go files
│   ├── cuda/            # backend infrastructure + per-family Go files
│   │   └── kernels/
│   │       ├── sources/ # semantic families (template/CUDA sources)
│   │       ├── modules/ # compiled images grouped by ABI/compatibility
│   │       └── ...      # unified Python generator and catalog
│   └── rocm/
├── view/               # representation metadata and borrow semantics
├── dispatch/           # existing typed operation identity and selection
└── docs/
    ├── kernel-taxonomy.md
    └── kernel-catalog.md
```

Prefer file-level categorization in the existing backend Go packages before
introducing Go subpackages; moving implementations can otherwise introduce
cycles or expose private driver/context types. Native modules may contain
several families for compatibility, so module boundaries do not need to
mirror semantic source directories. The CUDA [kernel directory](../backend/cuda/kernels/README.md)
already implements this source/module separation for all six implemented families.

Do not create empty packages solely to fill the taxonomy. Public
`vector`, `scalar`, `linalg`, `sparse`, `reduction`, `random`
and `convert` can initially remain convenience APIs delegating to canonical
operations. A semantic catalog identity is independent of the existing
typed dispatch tokens, which can legitimately differ by dtype, signature,
or synchronous/asynchronous form. Keep those dispatch identifiers stable
or explicitly migrate them; backend candidates implementing the same typed
contract should reuse that token, not create another mathematical operation.

The [machine-readable taxonomy index](kernel-taxonomy.json) records the
ordered family and leaf IDs.

See the [current kernel catalog](kernel-catalog.md) for the actual
operation and implementation inventory and a migration checklist. The
[machine-readable CUDA catalog](../backend/cuda/kernels/catalog.json) is
checked by the existing Python generator test profile to ensure all native
PTX entry points are classified exactly once per module.

## 7. Background

The taxonomy is a project-specific design, inspired by computational and
communication motifs, not a claim that existing standards already define a
universal MECE list. Useful references:

- [The Landscape of Parallel Computing Research: A View from Berkeley](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2006/EECS-2006-183.html)
  — parallel computational motifs and hardware performance considerations.
- [Netlib BLAS Quick Reference Guide](https://netlib.org/lapack/lug/node145.html)
  — vector and matrix operation contracts.
