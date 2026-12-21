# Matrix data structures

Storage formats for general numerical algorithms. The dense row-major
implementation, immutable CSC structural patterns and canonical numerical
CSR storage are available; COO remains reserved.

| Path | Responsibility |
|---|---|
| [`dense`](dense) | Implemented: generic owning row-major matrices, borrowed row/data access, detached clones |
| [`permutation`](permutation) | Immutable new-to-old index permutations, inverse, gather and scatter |
| `sparse/coo` | Coordinate entries and sparse matrix construction |
| [`sparse/csr`](sparse/csr) | Immutable canonical numerical CSR, CSC-to-CSR conversion, row access and slot lookup |
| `sparse/csc` | Immutable canonical CSC sparsity patterns, coordinate construction and slot lookup (numerical storage/operations reserved) |

Support real and complex scalar values where appropriate. Keep storage and
structural operations independent of numerical factorization and solver
algorithms, which belong in [algo/numeric](../../algo/README.md).
Circuit-specific matrix assembly and stamping belong to free-spice.
