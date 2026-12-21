# Preconditioners

A preconditioner is an approximate inverse operator: Apply produces
M^-1*b without modifying b. All built-in factors own their data, can be
reused with multiple RHS vectors and support independent concurrent calls.
The numerical factors are double-precision real or complex.

| Construction | Matrix / algorithm | Factor storage |
|---|---|---|
| Jacobi / JacobiDiagonal | Diagonal scaling | O(n) |
| BlockJacobi | Exact pivoted dense LU of contiguous diagonal blocks | Sum of block sizes squared |
| ILU0 | Incomplete LU, no pivoting or structural fill | O(nnz) |
| IC0 | Incomplete Cholesky on original lower structure | O(nnz) |
| SSOR | Symmetric successive over-relaxation triangular sweeps | O(nnz) |
| FromFactor | Adapter for a compatible direct factor | Underlying factor |

The CSR constructors assume canonical numerical storage. ILU0, IC0, SSOR
and Jacobi require the diagonal to be structurally present. Explicit zeros
are permitted in CSR, but a zero/small pivot causes an error unless the
chosen diagonal shift makes it usable. There is no automatic fill, pivot
perturbation, fallback or shift selection. Missing structural diagonal entries
are not inserted by the shift.

- `DiagonalShift` adds a nonnegative real shift to the preconditioner
  matrix only. It never changes A or the original residual.
- `PivotTolerance` sets an absolute pivot threshold (zero by default).
- `MaxBlockElements` bounds aggregate dense block storage.
- IC0 uses the supplied lower triangle and a real positive diagonal.
  Even an SPD matrix can cause incomplete Cholesky breakdown.
- SSOR requires both triangles, real positive diagonal and 0 < omega < 2;
  for a Hermitian matrix it represents
  (D+omega L) D^-1 (D+omega U) / (omega(2-omega)).

CG/PCG and MINRES require the chosen preconditioner to be Hermitian positive
definite. Jacobi with positive diagonal, block Jacobi of an HPD matrix,
IC0 and SSOR of a Hermitian matrix with positive diagonal meet this
contract (up to numerical error). A general ILU0 factor is not guaranteed
HPD; use it with GMRES or BiCGSTAB.

See [iterative](../iterative/README.md) for examples and benchmarks.
