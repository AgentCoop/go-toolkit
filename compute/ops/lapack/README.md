# Dense LAPACK operations

The package provides a native, typed dense linear algebra layer on top of
the compute runtime. It is an initial implementation of the core LAPACK
families, not a Fortran/C LAPACK ABI or a complete Netlib distribution.

All routines below support `Float32()`, `Float64()`, `Complex64()` and
`Complex128()` on native Go CPU and CUDA. CUDA uses the numerical PTX
module (CUDA 12.9+, SM 5.0+). Neither backend requires a vendor BLAS/LAPACK
library. The CUDA reference implementations use dependency-ordered
device-side algorithms, with limited parallelism; they are intended for
correctness and portability rather than vendor-library performance.

## Routine coverage

| Family | Methods | Contract |
| --- | --- | --- |
| General LU | GETRF | Rectangular LU with partial pivoting |
| General systems | GETRS, GESV, GETRI | Reuse the LU factor, factor-and-solve, or form its inverse |
| Positive definite | POTRF, POTRS, POSV, POTRI | Cholesky factor, factorized solve, factor-and-solve, inverse |
| Triangular | TRTRS, TRTRI | Solve (reuses BLAS TRSMEx) or form an inverse |
| Orthogonal factors | GEQRF, GELQF | Compact Householder QR or LQ |
| Rank revealing QR | GEQP3 | Column-pivoted Householder QR |
| Explicit Q | ORGQR, ORGLQ (UNGQR, UNGLQ) | Materialize full or thin orthogonal/unitary Q |
| Implicit Q | ORMQR, ORMLQ (UNMQR, UNMLQ) | Left/right application of Q, Q^T or Q^H |
| Least squares | GELS | Full rank QR/LQ least squares or minimum norm |
| Rank deficient least squares | GELSS | Truncated thin SVD least squares, numerical rank |
| Symmetric/Hermitian eigenproblem | SYEV, HEEV | All eigenvalues and orthonormal eigenvectors |
| Singular value decomposition | GESVD | Thin SVD, including rectangular and rank-deficient matrices |

All families except GELSS have corresponding `Async` methods.

## Storage and execution

- Arguments are typed `view.Matrix[T]` or `view.Vector[T]` on exactly
  the same opened device as the execution/stream. Signed strides are
  supported; no column-major or packed-contiguous storage is required.
- Matrices and supplied auxiliary arrays must not overlap. Overlap checks
  are conservative; even views with disjoint logical entries can have
  overlapping byte regions. Internally overlapping layouts are rejected.
- The buffers are caller-owned and must remain live until asynchronous
  work finishes. No automatic upload/download of operands takes place.
- Factorizations overwrite A. Inverses and explicit Q generation write
  to a separate destination, leaving the input factor available for reuse.
- Synchronous numerical errors are returned directly; asynchronous
  numerical errors are observed when the stream is synchronized.
  CUDA checks use a small status readback rather than transferring
  numerical arrays. A numerical failure may leave partial factors or
  outputs; it does not roll back earlier work.
- Pivots and rank use resident int64 vectors; Householder coefficients use
  T; eigenvalues and singular values use resident float64 vectors even
  with single precision matrices.

## LU and positive definite systems

Let A be m by n and k = min(m,n). For GETRF, supply piv of length k.
At step i, piv[i] is the zero-based row swapped with row i; the strict
lower triangle contains L (unit diagonal implicit) and the upper
triangle contains U. The sequential row swaps define P*A_original=L*U.
For nonsingular square A, GETRS solves using the factor with NoTrans,
Trans or ConjTrans and overwrites the n by nrhs matrix B with X.
GESV combines GETRF and GETRS for NoTrans. GETRI writes an n by n inverse
from an existing LU factor.

For real symmetric or complex Hermitian positive-definite A, POTRF reads
only the selected triangle and stores L or U there, so
A_original=L*L^H or U^H*U. The imaginary part of a Hermitian diagonal is
ignored. POTRS and POSV overwrite B; POTRI writes the full n by n inverse.

TRTRS and TRTRI accept `linalg.TriangularOptions` with Left side, Upper
or Lower triangle, Unit or NonUnit diagonal, and any transpose mode.
TRTRI writes the full inverse of op(A), including zeros outside the
resulting triangle.

For a simulator that repeatedly solves with the same coefficient matrix,
factor once and reuse the factor for each new right-hand side:

```go
// a: square device-resident matrix; piv: int64 vector of length n.
// b: n-by-nrhs matrix holding the current right-hand sides.
ops := lapack.Float64()
if err := ops.GETRF(ctx, exec, a, piv); err != nil {
    return err
}
if err := ops.GETRS(ctx, exec, a, b, piv, linalg.NoTrans); err != nil {
    return err
}
// b now holds the solutions; a and piv can be reused by subsequent GETRS.
```

Refactor whenever the coefficient matrix changes. Prefer solving to
forming explicit inverses in production numerical algorithms.

## QR, LQ and least squares

For A of shape m by n, tau must have length k = min(m,n). GEQRF stores R
above the diagonal and reflector vectors below it; GELQF stores L below
the diagonal and reflector vectors above it. LQ uses the internal
coefficients of QR(A^H); this compact representation is not a promise
of LAPACK reflector ABI interoperability.

GEQP3 has the additional output piv of length n. It contains a zero-based
column permutation with A_original[:,piv] = Q*R; it does not implement the
reference LAPACK input fixed-column flags.

ORGQR generates Q of size m by q with 0 <= q <= m (full or leading
columns); ORGLQ generates Q of size q by n with 0 <= q <= n (full or
leading rows). ORMQR and ORMLQ apply Q to a disjoint B via
`lapack.QOptions{Side: linalg.Left, Trans: linalg.ConjTrans}` (or any
other supported side/transpose).

GELS accepts B with max(m,n) rows, containing the original m rows of
right-hand sides. It overwrites the first n rows with X. Tall systems use
QR; wide systems use LQ for the minimum-norm solution. This driver
supports A*X=B only and assumes full rank. Exact zero triangular pivots
are reported as rank deficiency; use GELSS for numerical rank decisions.

## Spectral decompositions and rank-deficient least squares

SYEV and HEEV use cyclic Jacobi iterations on a symmetric/Hermitian n by n
matrix. Supply Z of shape n by n for orthonormal eigenvectors and W of
length n for eigenvalues, sorted in ascending order. Only the selected
triangle is read. A is overwritten as workspace.

GESVD computes A_original = U*diag(sigma)*VH with a one-sided Jacobi
algorithm (not an eigenproblem of the normal equations). For k=min(m,n),
U is m by k, VH is k by n, and sigma is length k in descending order.
Both tall and wide matrices are supported. A is overwritten.

Both algorithms take `JacobiOptions`: MaxSweeps defaults to 100;
Tolerance defaults to eight times the machine epsilon of the input
scalar precision. They report ErrNoConvergence if the iteration limit
is exhausted, and do not provide full-spectrum accuracy guarantees for
ill-conditioned or extreme-scale inputs.

GELSS takes A (m by n), read-only B (m by nrhs), X (n by nrhs), U (m by k),
VH (k by n), sigma (k), rank (length 1), rcond and JacobiOptions. It solves
the least-squares problem using only singular values greater than
rcond*sigma[0], with negative rcond selecting the input's machine epsilon.
The result is the minimum-norm solution for the retained numerical rank.
It is intentionally synchronous to avoid consuming unconverged factors.

## Remaining scope

The implementation does not cover every routine in reference LAPACK.
Remaining families include symmetric/Hermitian indefinite pivoting
(SYTRF/HETRF and related drivers), banded/tridiagonal/packed direct solvers,
general and generalized eigensystems and Schur/QZ, other factorization
variants, expert solve drivers, refinement/error estimates, condition
estimation and equilibration. Blocked algorithms, parallel/tiled
accelerator implementations, spectral subsets, divide-and-conquer and
MRRR algorithms are also future work.

## Validation

The LAPACK correctness suite exercises both CPU and physical CUDA across
the four dtypes, signed strided views, reconstruction, orthogonality,
multiple RHS, transpose and triangle options, rank deficiency, and
numerical errors.

```sh
go test ./compute/backend/cuda -run '^TestLAPACKBackends$'
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
    go test -count=1 ./compute/backend/cuda -run '^TestLAPACKBackends$'
python3 scripts/test.py generator
```
