# Sparse symbolic ordering

`Analyze` builds an immutable plan for a square CSC structure. Its permutation
uses new-to-old indices: A'[i,j] = A[rows[i], cols[j]]. `PermuteValues` maps an
original CSC value array to the permuted CSC layout. It does not inspect
numeric values. `WithPermutation` accepts explicit valid permutations.

| Method | Graph / algorithm | Permutation |
|---|---|---|
| Natural | Elimination in original order on A+Aᵀ structure | Identity |
| RCM | Reverse Cuthill–McKee with deterministic degree-ordered BFS | Symmetric |
| MinimumDegree | Exact degree with indexed heap updates and explicit clique fill | Symmetric |
| ColumnMinimumDegree | Exact degree on column intersection graph (structural AᵀA) | Columns only |
| BlockTriangular | Maximum bipartite matching followed by strongly connected components | Rows and columns, matched diagonal blocks |

The degree algorithms are **not AMD or COLAMD**. Their explicit graph and
fill cost is bounded by `MaxEdges`; they are reference methods. BTF fails with
`ErrStructurallySingular` if no perfect structural matching exists and exposes
`BlockOffsets` for the permuted upper block triangular form. A full matching
does not ensure numerical invertibility. `StructuralRank` also works on
rectangular patterns.

Elimination-tree parents use reordered graph indices, with -1 for roots.
Graph edges, symbolic fill and triangular factor size are model statistics,
not exact predictions of pivoted general LU. BTF and custom permutations
do not construct an elimination graph/tree. All plan metadata is immutable;
the numeric factorization is responsible for partial pivoting.
