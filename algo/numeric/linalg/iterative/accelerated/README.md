# Resident CG / PCG

This package implements float64 and complex128 CG/PCG on CPU or CUDA
executions. It uses compute's existing typed operations; there is no
private dispatch registry, custom CUDA kernel or automatic CPU fallback.

- Dense: borrow a view.Matrix for GEMV.
- CSR: borrow a validated compute/ops/sparse.CSRMatrix for SpMV.
- Jacobi: borrow a resident diagonal and apply elementwise division.
- NewFunc: supply a custom resident operator/preconditioner.
- NewCGWorkspace: own five scratch vectors on the selected device,
  reused over independent solves. Close before closing the runtime.

```go
A, err := accelerated.CSR(deviceMatrix)
if err != nil {
    return err
}
M, err := accelerated.Jacobi(deviceDiagonal)
if err != nil {
    return err
}
workspace, err := accelerated.NewCGWorkspace[float64](ctx, exec, n)
if err != nil {
    return err
}
defer workspace.Close()

// x contains the initial guess, often initialized with vector.Fill(..., 0).
stats, err := workspace.Solve(ctx, A, x, b, accelerated.Options[float64]{
    Preconditioner: M,
    RelativeTolerance: 1e-8,
})
```

x and b are disjoint caller-owned resident views. x is overwritten by the
last iterate, b and coefficients are not modified. The coefficient and
preconditioner storage must not overlap mutable x or workspace. Workspace
is not concurrent-safe; use separate workspaces per independent solve.
Operators are required to be fixed and Hermitian positive definite for CG.
The caller guarantees a Jacobi diagonal is finite, real and strictly positive.

The method is synchronous: matrix-vector products, updates and numerical
vector storage stay on the chosen execution device; scalar norm/dot
reductions are synchronized to drive the recurrence and convergence checks.
No numerical vector is implicitly downloaded. Like the host method,
convergence is verified against the actual unpreconditioned residual.
For the moment, GMRES, BiCGSTAB, MINRES and incomplete-factor construction
remain host algorithms; see the [iterative overview](../README.md).

The hardware tests cover real CSR and complex dense PCG, repeated workspace
use, iteration exhaustion and buffer cleanup. The benchmark excludes
initialization/uploads/downloads and uses a reused resident workspace.
