# Numerical linear algebra

This directory contains algorithm-level APIs for solving and diagnosing
linear systems. Storage belongs to `ds/matrix`; low-level resident numerical
kernels belong to `compute/ops`. The host direct solver does not depend on
the compute runtime.

```mermaid
flowchart TD
    A[Matrix storage: dense / immutable CSC] --> B[Symbolic analysis and ordering]
    A --> C[Equilibration]
    B --> D[Sparse numerical LU]
    C --> D
    C --> E[Native dense / tridiagonal LU]
    C --> F[Compute-backed dense factors]
    D --> G[Reusable factor interface]
    E --> G
    F --> G
    G --> H[Normal / transpose / adjoint solve]
    G --> I[Condition estimation]
    H --> J[Iterative refinement with original matrix]
    F --> K[CPU or CUDA LAPACK kernels]
    A --> L[Dense / CSR / matrix-free operator]
    A --> M[Approximate inverse / preconditioner]
    L --> N[Krylov solvers]
    M --> N
    N --> O[Verified original residual]
    L --> P[Resident CG / PCG]
    P --> Q[CPU or CUDA vector and sparse kernels]
```

| Package | Responsibility |
|---|---|
| [direct](direct) | Allocation-free one-shot dense solve; owned dense, tridiagonal and sparse LU factors; transpose / adjoint solves; multiple RHS; diagnostics |
| [ordering](ordering) | Natural, RCM, exact minimum degree, exact column-intersection minimum degree, structural rank, matched block triangular form and reusable symbolic CSC plans |
| [scaling](scaling) | Max-norm row/column scaling and iterative Ruiz equilibration; mapping original and scaled systems |
| [decomposition](decomposition) | Owned, compute-backed dense LU, Cholesky and Householder QR; host convenience and resident multi-RHS operations |
| [decomposition/host](decomposition/host) | Native column-pivoted Householder QR, rank estimation, minimum-norm least squares |
| [operator](operator) | Dense, CSR, CSC-to-CSR and matrix-free host mappings |
| [iterative](iterative) | CG/PCG, restarted GMRES, BiCGSTAB, MINRES; convergence diagnostics; sparse Newton callback |
| [iterative/accelerated](iterative/accelerated) | Resident CPU/CUDA CG/PCG, reusable workspace |
| [preconditioner](preconditioner) | Jacobi, Block Jacobi, ILU(0), incomplete Cholesky, SSOR and direct factor adapter |
| eigen | Reserved for algorithm-level eigenvalue methods |

## Sparse lifecycle

A pattern and its symbolic plan are immutable and can be shared across
Newton iterations, time steps and parameter sweeps. Changing values requires
a new **numerical** factor; changing only the RHS does not. A change to the
structure requires a new plan. The factorization still uses numerical
partial row pivoting; the symbolic analysis does not prescribe pivots.

```go
plan, err := ordering.Analyze(ctx, pattern, ordering.Options{
    Method: ordering.MinimumDegree,
})
if err != nil {
    return err
}

// Repeat when numerical values change; values are in original CSC order.
factor, err := direct.FactorSparseAnalyzed(ctx, plan, values,
    direct.SparseOptions{})
if err != nil {
    return err
}
x, err := factor.Solve(ctx, rhs)
if err != nil {
    return err
}
// The same factor can solve another RHS or A^H * xAdj = rhsAdj.
xAdj, err := factor.SolveConjTranspose(ctx, rhsAdj)
```

For sparse Newton, pass the same plan in
`nonlinear.SparseNewtonOptions{Symbolic: plan}` when solving with the exact
pattern used to build it. Custom linear solver callbacks remain supported.
Unconfigured callers retain natural-order factorization.

## Scaling and numerical diagnostics

The scaling API uses the convention `A_scaled = Dr * A * Dc`. The wrapper
maps RHS and solution coordinates, including transpose modes, so the caller
continues to work with the original system.

```go
eq, err := scaling.EquilibrateSparse(ctx, pattern, values,
    scaling.Options{Method: scaling.Ruiz})
if err != nil {
    return err
}
scaledValues, err := scaling.ApplySparse(eq, pattern, values)
if err != nil {
    return err
}
numeric, err := direct.FactorSparseAnalyzed(ctx, plan,
    scaledValues, direct.SparseOptions{})
if err != nil {
    return err
}
factor, err := scaling.WrapFactor(eq, numeric)
if err != nil {
    return err
}

// Diagnose ORIGINAL A, not A_scaled.
cond, err := direct.EstimateSparseCondition(ctx, pattern, values,
    factor, direct.ConditionOptions{})
if err != nil {
    return err
}
result, err := direct.RefineSparse(ctx, pattern, values, rhs,
    factor, nil, direct.RefinementOptions{})
if err != nil {
    return err
}
// Inspect result.Converged, result.BackwardError and cond.Reciprocal.
```

The inverse 1-norm is estimated by repeated solves with the factor and its
adjoint; it is not an exact condition number unless `Exact` is requested
(one solve per basis vector). Refinement computes a compensated residual
with FMA product error terms and reports componentwise backward error. A
small backward error is not proof of small forward error for ill-conditioned
systems. Stagnation and iteration limits are explicit in the result. A factor
supplied to diagnostics must represent the original matrix.

## Compute-backed dense factors

Use the native direct API for small host-only problems. When data or repeated
dense solves already use a compute execution, reuse the existing LAPACK
kernels through `decomposition`. There is no implicit backend fallback.

```go
factor, err := decomposition.FactorLU(ctx, exec, n, a)
if err != nil {
    return err
}
defer factor.Close()

x, err := factor.Solve(ctx, rhs) // host slices, explicit staging on CUDA
if err != nil {
    return err
}
err = factor.SolveResident(ctx, deviceRHS, direct.NoTranspose)
// deviceRHS is overwritten, factor remains resident.
```

The runtime must outlive the factor. The existing compute LAPACK routines
also provide LQ, rank-revealing QR, SVD and symmetric/Hermitian eigensolvers;
those broader high-level decomposition workflows are not duplicated here.

## Sparse ordering benchmark

Run on AMD Ryzen 7 8700F, Linux/amd64, with the native sparse LU reference.
Each benchmark analyzes once and times repeated numerical factorization
(including value remapping), not symbolic analysis or RHS solves. Median
of three 300 ms benchmark samples:

| Matrix | Ordering | Numeric factor | Stored L/U entries | Allocated bytes/op |
|---|---|---:|---:|---:|
| 250-node star | Natural | 90.36 ms | 62,500 | 13,954,960 |
| 250-node star | Minimum degree | 0.171 ms | 748 | 224,889 |
| 20 × 20 five-point Poisson grid | Natural | 5.08 ms | 15,638 | 2,809,787 |
| 20 × 20 five-point Poisson grid | Minimum degree | 1.91 ms | 7,058 | 1,264,149 |

The star intentionally puts a high-degree hub first in natural order; its
dramatic gain is not a general speedup claim. The grid also benefits, but
actual fill depends on topology and numerical pivoting. The benchmark
excludes ordering analysis and is not a CPU/GPU comparison.

```bash
go test -run '^$' -bench '^Benchmark(Star|Grid)Factor$' -benchtime=300ms -count=3 ./algo/numeric/linalg/direct
go test -race ./algo/numeric/linalg/...
```

## Iterative solvers (Phase 2)

For large sparse systems, select the method from the matrix properties:
CG/PCG for HPD matrices, MINRES for Hermitian indefinite matrices, and
restarted GMRES or BiCGSTAB for general nonsymmetric matrices. Build
preconditioners independently and reuse them when the numerical matrix is
unchanged. Sparse Newton can opt into a Krylov callback; the direct
default is not changed.

See [iterative](iterative/README.md) for examples, failure semantics and
measured native/compute CPU/CUDA benchmarks. Matrix storage remains in
`ds/matrix`; host numerical algorithms are independent of compute.

## Current boundaries

The minimum-degree strategies use explicit graph elimination, not
production AMD/COLAMD quotient-graph implementations. Column-intersection
ordering may be costly for dense rows. Symbolic graph statistics describe
a symmetric graph model and are not exact predictions of pivoted
unsymmetric LU. BTF exposes block boundaries but the current numerical
solver factors the reordered whole matrix. Separate graph and numerical
fill limits bound stored entries. A sparse supernodal/multifrontal solver,
sparse exact Cholesky/LDL and general banded solvers remain future work.
Resident GMRES/BiCGSTAB/MINRES, adaptive/multilevel and pivoted incomplete
preconditioners and fused or pipelined GPU Krylov reductions are future work.
