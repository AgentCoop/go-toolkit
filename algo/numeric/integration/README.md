# Numerical quadrature

Scalar definite and improper integrals. This package is for integrating
functions, not advancing differential equations in time.

| Method | Use case |
|---|---|
| Integrate / GaussKronrod | Default embedded 7/15 adaptive open rule |
| AdaptiveSimpson | Smooth functions with finite endpoint values, reuses samples |
| Composite | Fixed midpoint, trapezoid, or Simpson grid |
| GaussLegendre | Fixed n-node Gaussian quadrature, smooth functions |
| Romberg | Smooth functions; extrapolated nested trapezoidal rules |
| Improper | Infinite half-line or whole real line via a coordinate transform |

```go
f := func(_ context.Context, x float64) (float64, error) {
    return math.Exp(-x*x), nil
}
r, err := integration.Improper(ctx, f, math.Inf(-1), math.Inf(1),
    integration.Options{AbsoluteTolerance: 1e-10, RelativeTolerance: 1e-10})
if err != nil {
    return err
}
fmt.Println(r.Value, r.AbsError, r.Evaluations) // sqrt(pi)
```

Adaptive methods subdivide the panel with the largest estimated error using a
priority heap. They stop when the global estimate is below
max(absolute tolerance, relative tolerance × absolute integral). Breakpoints
can partition the interval at known discontinuities; prefer open Gauss–Kronrod
for interior jumps or integrable endpoint singularities. Fixed rules report
completion rather than estimated accuracy (Estimated is false). Reversed
bounds change the sign. Evaluation and interval limits bound adaptive work;
cancellation and callback errors are propagated.

Error estimates are heuristic, not certified bounds. They can underestimate
very narrow peaks or highly oscillatory functions; split intervals with known
structure and check convergence empirically. Improper integration does not
prove integrability. Gauss–Legendre constructs its own nodes/weights, with
O(n²) setup and n integrand evaluations. Adaptive storage is O(number of panels).
