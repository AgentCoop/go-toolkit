# Matrix data structures

These directories reserve storage formats for use by general numerical algorithms.
No matrix implementation is available yet.

| Path | Planned responsibility |
|---|---|
| `dense` | Contiguous dense matrix storage |
| `sparse/coo` | Coordinate entries and sparse matrix construction |
| `sparse/csr` | Compressed sparse row storage and row-oriented operations |
| `sparse/csc` | Compressed sparse column storage and column-oriented operations |

Support real and complex scalar values where appropriate. Keep storage and
structural operations independent of numerical factorization and solver
algorithms, which belong in [algo/numeric](../../algo/README.md).
Circuit-specific matrix assembly and stamping belong to free-spice.
