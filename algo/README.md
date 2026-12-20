# Algorithms

This directory is organized by problem domain. The catalog below records the implemented packages and remaining roadmap. A directory containing only `.gitkeep` is reserved for a future implementation and is not an importable Go package. Remove the marker when real source is added.

## Catalog

| Path (relative to `algo/`) | Scope | Status |
|---|---|---|
| `graphs/traversal` | BFS, DFS, bidirectional search | Planned |
| `graphs/topsort` | Topological ordering and dependency analysis (implemented) | Implemented |
| `graphs/shortestpath` | Dijkstra, Bellman–Ford, Floyd–Warshall, A*, Johnson | Planned |
| `graphs/spanningtree` | Prim, Kruskal, Borůvka | Planned |
| `graphs/connectivity` | Connected components, strongly connected components, articulation points, bridges | Planned |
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
| `numeric/linalg/direct` | Direct linear system solvers | Partial: dense pivoted solve |
| `numeric/linalg/iterative` | CG, GMRES and other iterative linear system solvers | Planned |
| `numeric/linalg/decomposition` | LU, QR, Cholesky, SVD | Planned |
| `numeric/linalg/eigen` | Eigenvalue and eigenvector algorithms | Planned |
| `numeric/linalg/preconditioner` | Preconditioning of linear systems | Planned |
| `numeric/linalg/ordering` | AMD, COLAMD, block triangular form and symbolic sparse analysis | Planned |
| `numeric/linalg/scaling` | Matrix equilibration and numerical scaling | Planned |
| `numeric/nonlinear` | Nonlinear systems, Newton, damping, line search, continuation | Partial: damped Newton |
| `numeric/roots` | Scalar root finding: bisection, Newton–Raphson, secant, Brent | Planned |
| `numeric/integration` | Numerical quadrature | Planned |
| `numeric/differentiation` | Finite differences, gradients and Jacobians | Partial: forward Jacobian |
| [`numeric/differentiation/autodiff`](numeric/differentiation/autodiff/README.md) | Forward and reverse automatic differentiation; resident matrix reverse AD | Implemented |
| `numeric/interpolation` | Linear, polynomial, spline and shape-preserving interpolation | Planned |
| `numeric/approximation` | Least squares and polynomial approximation | Planned |
| [`numeric/ode`](numeric/ode/README.md) | Explicit / implicit ODE solvers, fixed and adaptive steps | Implemented |
| [`numeric/ode/accelerated`](numeric/ode/accelerated/README.md) | Compute-backed CPU/CUDA ODE solvers and hybrid LAPACK adapter | Implemented |
| `numeric/dae` | Implicit DAE solvers, backward Euler, trapezoidal and BDF | Planned |
| `numeric/timestepping` | Prediction, local error estimates, adaptive step size and generic integration history | Partial: adaptive controller |
| `numeric/polynomial` | Polynomial evaluation, arithmetic and roots | Planned |
| `optimization/linear` | Linear programming | Planned |
| [`optimization/nonlinear`](optimization/README.md) | Gradient, quasi-Newton and derivative-free optimization | Planned |
| [`optimization/stochastic`](optimization/README.md) | SGD, momentum/Nesterov, AdaGrad, RMSProp, Adam/AdamW (native and compute-backed) | Implemented |
| `optimization/integer` | Integer and mixed-integer optimization | Planned |
| `optimization/heuristic` | Genetic algorithms, simulated annealing, particle swarm | Planned |
| `optimization/constraint` | Constraint propagation, search, satisfiability | Planned |
| `geometry/planar` | Two-dimensional computational geometry | Planned |
| `geometry/spatial` | Higher-dimensional computational geometry | Planned |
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

The numerical packages are independent of circuit simulation. Matrix storage
belongs in [ds/matrix](../ds/matrix/README.md). Separate linear factorization,
nonlinear equation solving, implicit integration, and adaptive time stepping.
Use `numeric/roots` for scalar root finding, `numeric/nonlinear` for nonlinear
systems, `optimization/nonlinear` for objective minimization, and
`numeric/integration` for numerical quadrature rather than ODE/DAE solving.

The ODE package now uses independent dense pivoted elimination, damped Newton,
forward finite-difference Jacobians and an adaptive step controller. The
compute-backed implementation shares the algorithms and executes numerical
work through the registered compute CPU/CUDA device. Next
steps are reusable factorization, implicit DAE integration and sparse matrix
ordering and factorization. Circuit-specific semantics
and state management remain in the consumer application.
