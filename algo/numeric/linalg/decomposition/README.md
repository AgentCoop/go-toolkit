# Reusable compute-backed dense factors

`FactorLU` and `FactorCholesky` own a copy of the input matrix on the
chosen execution device. The result implements normal, transpose and
adjoint solves, including the `direct.Factor` interface for double precision.
It supports all four compute LAPACK scalar types (float32, float64,
complex64 and complex128). Cholesky uses the selected triangle under the
LAPACK Hermitian positive-definite input contract. These wrappers do not
perform additional symmetry verification.

`FactorQR` owns compact Householder vectors and coefficients. It supports
forming Q, applying Q or its transpose/adjoint, and repeated
full-column-rank overdetermined least squares using Q^H followed by
triangular substitution, without forming normal equations. Rank-deficient
or underdetermined least squares need the appropriate pivoted QR/SVD/LQ
operations in `compute/ops/lapack`.

Host-slice methods upload/download RHS storage on CUDA. Resident methods
use caller-owned compute views in place, avoiding factor/RHS transfers.
Neither approach silently falls back to another device. All methods here
are synchronous; use the existing LAPACK async operations directly for
stream-managed factorization. The factor owns its device buffers; call
`Close` (idempotent) before closing the runtime. Never copy a factor
object. Independent RHS calls may run concurrently and Close waits for
in-flight wrapper calls.

CPU and NVIDIA CUDA tests exercise complex LU/Cholesky including adjoints,
resident multiple RHS, repeated QR least squares and float32 LU. CUDA
tests skip when unavailable unless the project's CUDA_REQUIRE_GPU and
CUDA_REQUIRE_NUMERICAL_PTX settings require hardware.
