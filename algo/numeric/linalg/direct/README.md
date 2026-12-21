# Direct linear solvers

The host-only solver supports float64 and complex128.

| API | Matrix | Ownership / work |
|---|---|---|
| `SolveInPlace` | Row-major float64 | One-shot Gaussian elimination, O(1) auxiliary storage |
| `FactorDense` | Row-major square | Owned packed LU with partial pivoting, O(n²) factor storage |
| `FactorTridiagonal` | Three diagonals | Owned LU with adjacent row pivoting, O(n) work and storage |
| `FactorSparse` | Canonical CSC | Natural column order, partial row pivoting and dynamic numerical fill |
| `FactorSparseAnalyzed` | CSC and symbolic plan | Reusable row/column permutation and slot map; dynamic numerical pivots |
| `SolveSparse`, `SolveSparseAnalyzed` | CSC | Convenience one-shot factor and solve |
| `SolveMultiple` | Any factor | Row-major matrix of independent RHS columns |

Owned factors support `Solve`, `SolveTranspose`, and
`SolveConjTranspose`. They copy input values and do not mutate RHS slices.
Independent solves on a factor may run concurrently. Sparse numerical
factorization allocates fill on demand; `MaxEntries` bounds stored
numerical L/U entries (unit lower diagonal implicit). No dense n×n sparse
workspace is allocated.

An exact zero pivot, nonfinite intermediate result, invalid dimension, or
cancellation is an explicit failure. Partial pivoting does not detect every
ill-conditioned problem. Use `EstimateDenseCondition` /
`EstimateSparseCondition` and `RefineDense` / `RefineSparse` with the
original matrix and a corresponding factor. See the [linear algebra
overview](../README.md) for composition, examples and benchmarks.

The sparse LU algorithm is a reference implementation, not a
supernodal or multifrontal solver. The tridiagonal algorithm does not
cover general banded storage. The existing one-shot dense API is unchanged.
