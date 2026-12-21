# Nonlinear equations and nonlinear least squares

The dense, sparse and matrix-free equation solvers use the shared damped
Newton iteration engine. The linear solve technology is independent of
the nonlinear line search.

```mermaid
flowchart TD
    F[Residual f(x)] --> N[Shared damped Newton]
    J[Analytic or finite-difference Jacobian] --> D[Dense Newton or Broyden]
    S[CSC Jacobian + symbolic plan] --> P[Sparse Newton]
    V[Jacobian-vector product] --> K[Newton-GMRES]
    D --> N
    P --> N
    K --> N
    N --> A[Accepted iterate]
    C[Adaptive parameter continuation] --> D
    R[Rectangular residual/Jacobian] --> LM[Levenberg-Marquardt]
    LM --> Q[Augmented pivoted QR step]
```

| Solver | Suitable for | Jacobian |
|---|---|---|
| NewtonWorkspace | Small/medium dense square systems | Analytic or forward differences |
| SparseWorkspace | Sparse square systems | CSC values and optional reusable symbolic plan |
| BroydenWorkspace | Expensive Jacobians | Initial/periodic Jacobian and rank-one updates |
| KrylovWorkspace | Large matrix-free square systems | Analytic or directional finite-difference Jv |
| Continue | Parameter sweeps and homotopy | Dense Newton with adaptive increments |
| LMWorkspace | Overdetermined/noisy nonlinear fitting | Rectangular analytic or finite-difference Jacobian |

```go
x := []float64{1}
f := func(_ context.Context, x, r []float64) error {
    r[0] = x[0]*x[0] - 2
    return nil
}
var w nonlinear.NewtonWorkspace
stats, err := w.Solve(ctx, x, f, nil, nil, nonlinear.NewtonOptions{})
// x[0] ≈ sqrt(2). nil Jacobian selects finite differences.
```

Matrix-free solve:

```go
var w nonlinear.KrylovWorkspace
stats, err := w.Solve(ctx, x, residual, jacobianProduct, nil,
    nonlinear.KrylovOptions{
        Linear: iterative.Options[float64]{Restart: 30},
    })
```

An explicit Jacobian product is preferred for stiff or badly scaled problems;
directional finite differences are approximate and tight GMRES tolerances may
not be achievable. GMRES works in O(n × restart) basis storage, rather than a
dense n² Jacobian. An optional preconditioner factory may rebuild the inverse
approximation at each Newton step. The default GMRES relative tolerance is
1e-4; the nonlinear residual remains the convergence criterion.

Broyden refreshes its approximate Jacobian after a configurable number of
accepted steps and retries a singular stale factor once using a new Jacobian.
Continuation starts by solving at the initial parameter, then grows or shrinks
increments based on success. It follows locally accessible branches; it is
not pseudo-arclength continuation and does not guarantee traversal of folds.
LM minimizes half the squared residual norm via QR on [J; sqrt(damping)*I],
accepts only norm-reducing steps and reports whether a gradient or accepted
step criterion was met. Neither root solvers nor LM guarantee global
convergence or uniqueness.

All workspaces are reusable zero values, **not concurrent-safe**, and leave
caller state at the last accepted iterate on failure. Continuation leaves x
at the last successful parameter stage. Callback inputs are read-only,
outputs must be completely filled, and scratch slices must not be retained.
Dense StepLimit and AcceptTransition mirror the sparse safeguards.
