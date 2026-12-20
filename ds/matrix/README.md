# Matrix data structures

Storage formats for general numerical algorithms. The dense row-major
implementation is available; sparse formats remain reserved.

| Path | Responsibility |
|---|---|
| [`dense`](dense) | Implemented: generic owning row-major matrices, borrowed row/data access, detached clones |
| `sparse/coo` | Coordinate entries and sparse matrix construction |
| `sparse/csr` | Compressed sparse row storage and row-oriented operations |
| `sparse/csc` | Compressed sparse column storage and column-oriented operations |

Support real and complex scalar values where appropriate. Keep storage and
structural operations independent of numerical factorization and solver
algorithms, which belong in [algo/numeric](../../algo/README.md).
Circuit-specific matrix assembly and stamping belong to free-spice.
