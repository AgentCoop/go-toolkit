# Iterative linear solvers

Krylov methods solve A*x=b using matrix-vector products, rather than forming
a full numerical factorization. The host implementation supports float64
and complex128, including Hermitian inner products. Each solve owns its
work vectors; independently callable immutable operators/preconditioners can
be shared between solves.

| Method | Matrix contract | Preconditioning | Vector storage |
|---|---|---|---|
| CG / PCG | Hermitian positive definite | Fixed Hermitian positive definite M | O(n) |
| Restarted GMRES | General square, normally nonsingular | Right preconditioning | O(n*m + m²) for restart m |
| BiCGSTAB | General square, normally nonsingular | Right preconditioning | O(n) |
| MINRES | Hermitian, including indefinite | Fixed Hermitian positive definite M | O(n) |

GMRES uses twice-modified Gram–Schmidt, complex-compatible Givens rotations
and a bounded restart basis. Setting restart >= n allows a full Krylov
space (subject to the iteration/basis limits). MINRES uses the three-term
Hermitian Lanczos recurrence with incremental rotations, not GMRES or a
dense normal-equations solve. It checks the original residual each step.

CG and MINRES assume Hermitian structure; checks on observed inner products
and curvature can detect certain violations, not certify the entire matrix
or preconditioner. The caller must choose a compatible method.

## Operator contract

Use [operator](../operator) to construct an owned row-major dense matrix,
immutable row-oriented CSR operator, CSC-to-CSR adapter, or matrix-free
callback. The local operator interface is deliberately independent of the
compute runtime. `Apply(ctx,dst,src)` overwrites dst, and neither mutates nor
retains src. The two slices must not overlap.

The solver uses the same interface for a preconditioner, which computes
M^-1*src (not M*src). See [preconditioner](../preconditioner).

```go
A, err := operator.NewCSC(pattern, values)
if err != nil {
    return err
}
M, err := preconditioner.IC0(ctx, A.Matrix(), preconditioner.Options{})
if err != nil {
    return err
}
result, err := iterative.PCG(ctx, A, rhs, iterative.Options[float64]{
    Preconditioner: M,
    RelativeTolerance: 1e-8,
    MaxIterations: 500,
})
if err != nil {
    return err
}
// result.X contains the solution.
```

For a general nonsymmetric matrix, use ILU(0) with GMRES or BiCGSTAB:

```go
M, err := preconditioner.ILU0(ctx, A.Matrix(), preconditioner.Options{})
if err != nil {
    return err
}
result, err := iterative.GMRES(ctx, A, rhs, iterative.Options[float64]{
    Preconditioner: M,
    RelativeTolerance: 1e-8,
    Restart: 30,
})
```

## Stopping and failure

Every successful result verifies the original, unpreconditioned 2-norm
residual. The convergence target is

```
||b-A*x||₂ <= max(absolute_tolerance, relative_tolerance*||b||₂)
```

Defaults: relative tolerance 1e-8 (when both tolerances are zero), maximum
1000 iterations, GMRES restart 30, true-residual interval 25 for CG and
BiCGSTAB. Provide an initial guess via `Options.Initial`; it is copied.
A zero RHS with a zero initial guess requires no matrix products.
GMRES limits basis and triangular-workspace scalar elements (default ten
million, excluding common O(n) vectors).

Results contain the solution, convergence flag, stop reason, last verified
residual norm, relative residual (absolute when ||b||=0), iterations,
restarts, matrix products and preconditioner applications. Cancellation,
nonfinite arithmetic, observed invalid curvature, recurrence breakdown
and iteration exhaustion are explicit errors. Iteration exhaustion returns
ErrNoConvergence and the last iterate; a smaller residual does not imply
small forward error for an ill-conditioned matrix. The methods do not
silently switch algorithms. Extreme scalar inner products may overflow
or underflow; use the scaling package where appropriate.

## Nonlinear systems and repeated values

`CSCLinearSolver` adapts a Krylov method to a sparse linear-solve callback.
It converts CSC to CSR and rebuilds the numerical preconditioner for each
new matrix. It rejects nonconverged corrections rather than silently
accepting them.

```go
linearSolve := iterative.CSCLinearSolver(
    iterative.Options[float64]{
        Method: iterative.MethodGMRES,
        RelativeTolerance: 1e-10,
    },
    func(ctx context.Context, a *csr.Matrix[float64]) (operator.Operator[float64], error) {
        return preconditioner.ILU0(ctx, a, preconditioner.Options{})
    },
)
options := nonlinear.SparseNewtonOptions{LinearSolve: linearSolve}
```

If only the RHS changes, call Solve/CG/GMRES/etc. directly with the same
operator and preconditioner to avoid rebuilding them. If a direct factor
already exists, `preconditioner.FromFactor` can also expose it as an
approximate inverse. Existing nonlinear defaults remain unchanged.

## Resident CPU/CUDA execution

The [accelerated](accelerated) subpackage implements resident CG/PCG using
the existing compute GEMV/SpMV, BLAS updates, diagonal elementwise division
and scalar reductions. Host GMRES, BiCGSTAB, MINRES and incomplete-factor
preconditioners are not GPU implementations. A custom resident operator can
supply any compatible preconditioner; no implicit CPU fallback is used.

## Benchmarks

40×40 five-point Poisson grid (1,600 unknowns, 7,840 structural entries),
unit RHS, target relative residual 1e-8. AMD Ryzen 7 8700F, Linux/amd64.
Median of three 250 ms samples. The native Krylov solves below reuse the
CSR operator and preconditioner unless setup is explicitly included. The
direct solver reuses a minimum-degree symbolic plan; its prebuilt LU solve
is measured separately from numerical factorization plus solve.

| Method | Time/solve | Iterations | Matrix products |
|---|---:|---:|---:|
| Native CG | 3.41 ms | 74 | 77 |
| PCG + Jacobi | 4.74 ms | 74 | 77 |
| PCG + IC(0) | 2.87 ms | 35 | 37 |
| Restarted GMRES + ILU(0) | 4.42 ms | 38 | 40 |
| BiCGSTAB + ILU(0) | 3.81 ms | 26 | 53 |
| Direct LU, reuse numeric factor | 0.056 ms | — | — |
| Direct LU, numeric factor and solve | 15.74 ms | — | — |
| Build IC(0) and run PCG | 3.00 ms | 35 | 37 |

The direct LU stores 41,408 numerical entries; IC(0) stores 4,720 lower
factor entries. IC(0)+PCG reduces iterations and the factorization cost
when values change, but reusing an existing LU factor is much faster for
many RHS of this unchanged matrix. Jacobi is only a constant rescaling
for a uniform Poisson diagonal, so it does not help this benchmark.
These are workload-specific measurements, not universal speedups.

For the same grid, the resident CG benchmark (workspace/CSR setup,
uploads and downloads excluded; zero guess reset included) reports:

| Backend | Median time | Iterations |
|---|---:|---:|
| Compute CPU | 10.27 ms | 74 |
| NVIDIA Quadro P2000, R580 CUDA driver | 8.62 ms | 74 |

For this small problem native Go is faster than either compute backend.
Scalar reduction synchronization and operation dispatch are significant
relative to the small matrix-vector products. Resident performance should
be reevaluated for larger problems and batched/asynchronous workflows.

```bash
go test -run '^$' -bench '^BenchmarkPoisson$' -benchtime=250ms -count=3 ./algo/numeric/linalg/iterative
go test -run '^$' -bench '^BenchmarkResidentCG$' -benchtime=250ms -count=3 ./algo/numeric/linalg/iterative/accelerated
```
