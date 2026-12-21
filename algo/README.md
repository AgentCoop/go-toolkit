# Algorithms

This directory is organized by problem domain. The catalog below records the implemented packages and remaining roadmap. A directory containing only `.gitkeep` is reserved for a future implementation and is not an importable Go package. Remove the marker when real source is added.

## Catalog

| Path (relative to `algo/`) | Scope | Status |
|---|---|---|
| `graphs/traversal` | BFS, DFS, bidirectional search | Planned |
| `graphs/topsort` | Topological ordering and dependency analysis (implemented) | Implemented |
| `graphs/shortestpath` | Dijkstra, Bellman–Ford, Floyd–Warshall, A*, Johnson | Planned |
| `graphs/spanningtree` | Prim, Kruskal, Borůvka | Planned |
| `graphs/connectivity` | Graph connectivity | Partial: weak and strongly connected components |
| `graphs/cycle` | Cycle detection and enumeration | Planned |
| `graphs/flow` | Maximum flow, minimum-cost flow | Planned |
| `graphs/matching` | Bipartite and general graph matching, assignment | Planned |
| `graphs/coloring` | Greedy coloring, DSATUR | Planned |
| `graphs/centrality` | PageRank, betweenness, closeness | Planned |
| `sorting` | Comparison and non-comparison sorting | Planned |
| `searching` | Binary, exponential, interpolation and ternary search | Planned |
| `selection` | Order statistics, quickselect, top-K | Planned |
| `sequence` | Subsequence, subarray, prefix and sliding-window algorithms | Planned |
| `combinatorics` | Permutations, combinations, Cartesian products, subsets | Planned |
| `interval` | Interval merging, intersection, subtraction and overlap | Planned |
| `text/matching` | KMP, Rabin–Karp, Boyer–Moore, Aho–Corasick | Planned |
| `text/distance` | Levenshtein, Damerau–Levenshtein, Hamming | Planned |
| `text/similarity` | Jaro–Winkler, Jaccard, Sørensen–Dice | Planned |
| `text/diff` | Myers, patience diff | Planned |
| [`numeric/linalg/direct`](numeric/linalg/direct/README.md) | Direct linear system solvers | Implemented: dense, tridiagonal and sparse LU; reusable factors, transpose solves, condition estimation and refinement |
| [`numeric/linalg/operator`](numeric/linalg/operator/README.md) | Matrix-free linear mappings | Implemented: dense, CSR, CSC adapter and callbacks |
| [`numeric/linalg/iterative`](numeric/linalg/iterative/README.md) | Krylov linear system solvers | Implemented: CG/PCG, restarted GMRES, BiCGSTAB, MINRES and verified convergence |
| [`numeric/linalg/iterative/accelerated`](numeric/linalg/iterative/accelerated/README.md) | Compute-resident Krylov solves | Partial: CG/PCG on CPU and CUDA |
| [`numeric/linalg/decomposition`](numeric/linalg/decomposition/README.md) | Dense factorizations | Partial: owned compute-backed LU, Cholesky and QR; other high-level decompositions reserved |
| [`numeric/linalg/decomposition/host`](numeric/linalg/decomposition/host/README.md) | Native rectangular factorizations | Implemented: column-pivoted Householder QR, numerical rank and minimum-norm least squares |
| `numeric/linalg/eigen` | Eigenvalue and eigenvector algorithms | Planned |
| [`numeric/linalg/preconditioner`](numeric/linalg/preconditioner/README.md) | Preconditioning of linear systems | Implemented: Jacobi, Block Jacobi, ILU(0), IC(0), SSOR and direct factor adapter |
| [`numeric/linalg/ordering`](numeric/linalg/ordering/README.md) | Sparse ordering and symbolic analysis | Implemented: RCM, exact minimum degree, column-intersection minimum degree, BTF, structural rank, reusable plans; AMD/COLAMD reserved |
| [`numeric/linalg/scaling`](numeric/linalg/scaling/README.md) | Matrix equilibration and numerical scaling | Implemented: dense/CSC max-norm and Ruiz scaling |
| [`numeric/nonlinear`](numeric/nonlinear/README.md) | Nonlinear equations and nonlinear least squares | Implemented: dense/sparse damped Newton, finite-difference Jacobian, Broyden, matrix-free Newton–GMRES, continuation and Levenberg–Marquardt |
| [`numeric/roots`](numeric/roots/README.md) | Scalar root finding | Implemented: bisection, Brent, Newton, secant, safeguarded Newton |
| [`numeric/integration`](numeric/integration/README.md) | Numerical quadrature | Implemented: fixed composite, Gauss–Legendre, Romberg, adaptive Simpson/Gauss–Kronrod, improper integration |
| `numeric/differentiation` | Finite differences, gradients and Jacobians | Partial: forward Jacobian |
| [`numeric/differentiation/autodiff`](numeric/differentiation/autodiff/README.md) | Forward and reverse automatic differentiation; resident matrix reverse AD | Implemented |
| `numeric/interpolation` | Linear, polynomial, spline and shape-preserving interpolation | Partial: piecewise linear interpolation |
| [`numeric/approximation`](numeric/approximation/README.md) | Numerical approximation | Implemented: weighted/ridge least squares, rank-aware minimum-norm solutions, scaled Chebyshev polynomial fitting |
| [`numeric/ode`](numeric/ode/README.md) | Explicit / implicit ODE solvers, fixed and adaptive steps | Implemented |
| [`numeric/ode/accelerated`](numeric/ode/accelerated/README.md) | Compute-backed CPU/CUDA ODE solvers and hybrid LAPACK adapter | Implemented |
| `numeric/dae` | Implicit DAE solvers, backward Euler, trapezoidal and BDF | Partial: integration coefficients and transfer functions; full DAE solver reserved |
| `numeric/timestepping` | Prediction, local error estimates, adaptive step size and generic integration history | Partial: adaptive controller |
| [`numeric/polynomial`](numeric/polynomial/README.md) | Polynomial algebra | Implemented: real/complex evaluation, arithmetic, calculus, division, construction and roots |
| `optimization/linear` | Linear programming | Planned |
| [`optimization/nonlinear`](optimization/README.md) | Gradient, quasi-Newton and derivative-free optimization | Planned |
| [`optimization/stochastic`](optimization/README.md) | SGD, momentum/Nesterov, AdaGrad, RMSProp, Adam/AdamW (native and compute-backed) | Implemented |
| `optimization/integer` | Integer and mixed-integer optimization | Planned |
| `optimization/heuristic` | Genetic algorithms, simulated annealing, particle swarm | Planned |
| `optimization/constraint` | Constraint propagation, search, satisfiability | Planned |
| `geometry/planar` | Two-dimensional computational geometry | Planned |
| [`geometry/spatial`](geometry/spatial/README.md) | Fixed-size vector, matrix, quaternion and spatial transform math | Implemented foundation |
| `geometry/triangulation` | Delaunay and related triangulations | Planned |
| `numbertheory` | GCD, prime sieves, modular arithmetic, primality | Planned |
| [`bitwise`](bitwise/README.md) | Generic word operations, bit fields, rank/select, mask compression/expansion, subset masks, Gray and Morton encoding | Implemented |
| `statistics` | Descriptive statistics, correlation, regression | Planned |
| `probability` | Probability distributions and distribution functions | Planned |
| `sampling` | Reservoir, weighted and Monte Carlo sampling | Planned |
| `signal` | FFT, DFT, convolution and digital filtering | Planned |
| `compression` | Lossless compression algorithms | Planned |
| `hashing` | Rolling, consistent and non-cryptographic hashing | Planned |
| `scheduling` | Round robin, weighted fair and deadline-based scheduling | Planned |
| `limiter` | Token bucket, leaky bucket and sliding-window rate limiting | Planned |
| `streaming` | Online estimation, HyperLogLog, Count-Min Sketch | Planned |
| [`learning`](learning/README.md) | Classical machine learning, neural networks, data processing and model evaluation | Phases 1–5 implemented: linear models, K-Means, PCA, preprocessing, metrics, KNN, Naive Bayes, CART, ensembles, SVM, density; AD, optimizers and dense/spatial/recurrent/attention neural networks |

## Design guidelines

- Group implementations by the problem they solve, not the algorithmic paradigm.
- Keep data structures in `ds`, language utilities in `lang`, and domain-specific algorithms in their consumer projects.
- Use narrow, consumer-defined input contracts and concrete outputs where practical. Do not introduce a common algorithm interface merely for uniformity.
- Prefer the Go standard library where it meets the need; implement additional algorithms when their behavior or educational value warrants it. Do not implement custom cryptographic primitives here.
- Document complexity, input assumptions, mutation, determinism, and numerical accuracy or stability when relevant.
- Add unit tests, benchmarks, and property or fuzz tests where appropriate.
- Preserve the existing `graphs/topsort` API until a separate graph-data-structure refactoring is undertaken.

## Numerical foundation

See [numeric/README.md](numeric/README.md) for the architecture and Phase 3 benchmarks.

The numerical packages are independent of circuit simulation. Matrix storage
belongs in [ds/matrix](../ds/matrix/README.md). Separate linear factorization,
nonlinear equation solving, implicit integration, and adaptive time stepping.
Use `numeric/roots` for scalar root finding, `numeric/nonlinear` for nonlinear
systems, `optimization/nonlinear` for objective minimization, and
`numeric/integration` for numerical quadrature rather than ODE/DAE solving.

The ODE package now uses independent dense pivoted elimination, damped Newton,
forward finite-difference Jacobians and an adaptive step controller. The
compute-backed implementation shares the algorithms and executes numerical
work through the registered compute CPU/CUDA device. Phase 1 added reusable direct factors, ordering and scaling; Phase 2 added Krylov solvers and preconditioners. Phase 3 adds scalar roots, quadrature, polynomial algebra, approximation, and nonlinear-system improvements. Advanced implicit DAE integration, interpolation and algorithm-level eigen methods remain separate roadmap items. Circuit-specific semantics
and state management remain in the consumer application.
