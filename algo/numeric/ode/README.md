# Ordinary differential equations

Typed, float64 host solvers for initial-value problems

    y'(t) = f(t, y),    y(t0) = y0.

The native package has no dependency on the compute runtime or native libraries.
For the compute-backed CPU/CUDA implementation and hybrid LAPACK adapter, see
[ode/accelerated](accelerated/README.md). Both paths share the integration
formulas, adaptive driver and Newton control policy. It
can be used for scalar equations or coupled vector systems. In particular,
it does not require the caller to manage Runge–Kutta stages, nonlinear
iteration, or integration history.

## Methods

| Method | Global order (smooth problems, fixed step) | Type | Adaptive estimate |
| --- | ---: | --- | --- |
| Euler | 1 | Explicit | Step doubling |
| Heun | 2 | Explicit RK | Step doubling |
| Midpoint | 2 | Explicit RK | Step doubling |
| RK3 | 3 | Classical explicit RK | Step doubling |
| RK4 | 4 | Classical explicit RK | Step doubling |
| RK23 (Bogacki–Shampine) | 3 | Embedded explicit RK 3(2) | Embedded |
| RK45 (Dormand–Prince) | 5 | Embedded explicit RK 5(4) | Embedded |
| BackwardEuler | 1 | Implicit, L-stable | Step doubling |
| Trapezoidal | 2 | Implicit, A-stable | Step doubling |
| ImplicitMidpoint | 2 | Implicit RK, A-stable | Step doubling |
| BDF2 | 2 | Implicit multistep | Fixed step only |

A-stable or L-stable refers to the linear test equation with a decaying
mode and exact implicit solves, not unconditional convergence of the
nonlinear solver. Trapezoidal and implicit midpoint can retain oscillations
in very stiff modes. Backward Euler and BDF2 are useful for stiff decay.
The BDF2 implementation starts with backward Euler, supports the shortened
final interval using variable-step-ratio coefficients, and restarts with
backward Euler if the ratio exceeds two. Adaptive BDF2 is not implemented.

## Example: RC charging

For a series resistor and capacitor driven by a constant 1 V source,

    dv/dt = (1 - v) / (R*C).

```go
package main

import (
    "context"
    "fmt"

    "go-toolkit/algo/numeric/ode"
)

func main() {
    const tau = 1e-3 // R*C, seconds
    result, err := ode.Solve(context.Background(), ode.Problem{
        Start: 0,
        End: 5 * tau,
        Initial: []float64{0},
        RHS: func(ctx context.Context, t float64, y, dy []float64) error {
            dy[0] = (1 - y[0]) / tau
            return nil
        },
        // Optional analytic derivative of f, used only by implicit methods.
        Jacobian: func(ctx context.Context, t float64, y, jac []float64) error {
            jac[0] = -1 / tau
            return nil
        },
    }, ode.Options{
        Method: ode.RK45,
        Adaptive: true,
        Step: 1e-4,
        MaxStep: 5e-4,
        AbsTol: 1e-9,
        RelTol: 1e-6,
    })
    if err != nil {
        panic(err)
    }
    fmt.Printf("t=%g s v=%g V\n", result.T, result.Y[0])
}
```

The exact voltage at five time constants is approximately 0.993262 V.
Switch to BackwardEuler, Trapezoidal or ImplicitMidpoint and keep Adaptive
enabled for an implicit adaptive solution. For a fixed-step BDF2 solution
set Method to BDF2, Adaptive to false and specify Step.

## Configuration and results

- The zero Options value selects fixed-step RK4. With Adaptive true and
  no method, the default is Dormand–Prince RK45.
- Step is the fixed or initial step magnitude. Zero chooses roughly
  one percent of the interval, respecting time representability and
  the bounds. A nonzero MinStep or MaxStep constrains proposed steps;
  the final interval may be shorter than MinStep. Integration also supports
  decreasing time. The last accepted time is exactly End.
- AbsTol and RelTol default to 1e-9 and 1e-6. AbsTolerances optionally
  overrides the absolute tolerance component by component. This is
  useful when states have different physical scales or units.
- MaxSteps defaults to one million attempts, including rejections.
  Cancellation is checked between evaluations, attempts, Newton iterations,
  and dense elimination work.
- Result.Y and Result.T hold the last accepted state. By default Times and
  States contain independent snapshots, including the initial state.
  FinalOnly disables history allocation; Observe still receives each
  accepted state, including the initial state. The observer may stream accepted
  states to a file or another consumer; it may stop integration by returning
  an error. Rejected trial states are never exposed as accepted data.
- Invalid inputs return a nil result. Integration failure returns the partial
  solution and error. The initial slice is never mutated. Callbacks receive
  borrowed, read-only input slices and must fill their output completely.
  The solver is synchronous; independent Solve calls share no mutable work
  buffers.

## Adaptive integration

The controller accepts when the maximum scaled component error is at most
one, using

    scale_i = atol_i + rtol * max(abs(y_old_i), abs(y_candidate_i))
    error   = max_i(abs(local_error_i) / scale_i).

RK23 and RK45 use the difference between the embedded formulas. Other
one-step methods compare one full step with two half steps, retaining the
two-half-step state without Richardson extrapolation. For equal half steps
of a method of order p, the estimate is (fine - coarse)/(2^p - 1).
A bounded proportional step-size controller uses the local error order to
grow or shrink the next step. Nonfinite internal trial values and recoverable
implicit convergence failures trigger rejection in adaptive mode. User RHS,
Jacobian, and observer errors terminate integration instead of being silently
retried. Minimum-step, time-representability, and attempt-limit failures
are reported explicitly.

Local tolerances are not a guarantee of global error; refine the tolerance
or step size and validate against known results for your application.

## Implicit integration

Implicit steps solve a nonlinear residual in the candidate state z,
for example for backward Euler:

    F(z) = z - y_old - h*f(t_new, z) = 0
    dF/dz = I - h*df/dy(t_new, z).

Trapezoidal, midpoint and BDF2 construct their corresponding residual and
Jacobian from the same RHS derivative. Newton uses a constant initial
predictor, residual-based convergence and a backtracking line search.
Newton.Tolerance defaults to 0.01 in the same weighted norm used by the
ODE solver; Newton.MaxIterations defaults to 20. A nonzero residual
receives at least one Newton correction by default. The Jacobian callback,
when provided, supplies df/dy, **not** dF/dz. Otherwise forward finite
differences approximate df/dy using n perturbation evaluations. Prefer
analytic Jacobians for highly stiff problems or strongly scaled variables.

The independent supporting packages are:

- [differentiation](../differentiation/jacobian.go): forward-difference
  Jacobian workspace.
- [nonlinear](../nonlinear/newton.go): reusable damped Newton solver with
  caller-defined residual, Jacobian and norm.
- [linalg/direct](../linalg/direct/dense.go): dense partial-pivoting solve.
  Supply Options.Newton.LinearSolve to use another implementation of the
  in-place row-major linear solve contract, e.g. a LAPACK adapter.
- [timestepping](../timestepping/controller.go): bounded error-based
  step-size multiplier.

Explicit stages require O(n) work storage for fixed stage count. Implicit
Newton uses O(n²) dense Jacobian storage and O(n³) arithmetic per dense
linear solve; the linear-solver hook does not remove dense Jacobian assembly.
All accepted states require O(n * accepted_steps) memory unless FinalOnly
is enabled. The native path does not dispatch GPU kernels; use [accelerated](accelerated/README.md)
for device-resident states. Neither path includes event root localization,
dense output interpolation, mass-matrix or general DAE solving.
Those belong to separate extensions or the numeric/dae package, especially
for modified nodal circuit analysis in free-spice.

## Tests

```sh
go test ./algo/numeric/...
go test -race ./algo/numeric/...
go test ./algo/numeric/ode -run '^$' -bench .
```

Tests verify convergence orders, adaptive rejection and tolerance control,
forward/backward integration, stiff decay, analytic and finite-difference
Jacobians, nonlinear Newton solves, custom linear solvers, shortened BDF2
steps, cancellation, nonfinite failures, history ownership, and endpoint
representability.
