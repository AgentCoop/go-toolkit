# Scalar root finding

Find zeros of a real scalar function without depending on the compute runtime.
Callbacks accept a context and return errors; cancellation and nonfinite values
are checked. Results contain the last evaluated root candidate, residual,
iteration/evaluation counts and stopping reason.

| Method | Inputs | Behavior |
|---|---|---|
| Bisection | Sign-changing interval | Predictable interval halving |
| Brent | Sign-changing interval | Inverse quadratic/secant interpolation with bisection safeguards |
| Newton | Initial guess and derivative | Local fast convergence; no global bracket |
| Secant | Two initial guesses | Open, derivative-free iteration |
| SafeguardedNewton | Interval and derivative | Newton proposals inside a sign-changing bracket, with bisection fallback |

```go
f := func(_ context.Context, x float64) (float64, error) {
    return math.Cos(x) - x, nil
}
r, err := roots.Brent(ctx, f, 0, 1, roots.Options{})
if err != nil {
    return err
}
fmt.Println(r.Root, r.Value, r.Evaluations) // root: 0.739085...
```

For continuous functions, a sign-changing bracket certifies existence (not
uniqueness). Bracketing methods stop on the requested interval tolerance, an
exact zero (or configured residual tolerance), or adjacent representable
endpoints. Open methods require residual convergence, not merely a small
step. Set both absolute and relative x tolerances and the residual tolerance
according to the units and conditioning of the equation. Nonzero residual
tolerance does not certify forward root accuracy. Iteration exhaustion or
open-method stagnation returns a non-nil error and the last candidate.

Complexity is proportional to the number of callback evaluations; each
method uses constant auxiliary storage. These are native Go algorithms.
