# Numerical algorithms

High-level numerical methods are separate from data structures in
`ds/matrix` and device-resident kernels in `compute/ops`. Use a native
solver for host data and a compute-backed implementation when operating on
resident CPU/CUDA buffers. Do not copy data to a device for tiny scalar
control operations merely because a GPU is available.

## Implemented foundation

```mermaid
flowchart TD
    R[Scalar roots] --> F[Numerical applications]
    Q[Quadrature] --> F
    P[Polynomial algebra] --> F
    A[Approximation] --> QR[Native pivoted QR]
    N[Nonlinear systems] --> D[Dense and sparse direct solvers]
    N --> K[Matrix-free Krylov methods]
    N --> QR
    K --> L[Linear operators and preconditioners]
    N --> S[Shared nonlinear line search]
    O[ODE and time stepping] --> N
    O --> C[Compute-backed solvers]
    C --> E[CPU / CUDA kernels]
```

| Package | Role |
|---|---|
| [roots](roots) | Real scalar zero finding |
| [integration](integration) | Fixed, adaptive and improper quadrature |
| [polynomial](polynomial) | Immutable real/complex polynomial algebra and roots |
| [approximation](approximation) | Weighted/ridge least squares and scaled polynomial fitting |
| [nonlinear](nonlinear) | Newton, Broyden, GMRES, continuation and nonlinear least squares |
| [linalg](linalg) | Direct, iterative and decomposition APIs, ordering and preconditioning |
| [ode](ode) | Explicit/implicit ODE integration and acceleration |
| differentiation | Finite-difference Jacobian and automatic differentiation |
| [differentiation/autodiff](differentiation/autodiff) | Forward/reverse and resident automatic differentiation |
| autodiff | Sparse forward-mode dual numbers |
| interpolation | Piecewise linear interpolation |
| dae | Implicit formula coefficients and transfer functions |
| timestepping | Adaptive step controller |

Phase 3 adds the first five packages' numerical methods and
[linalg/decomposition/host](linalg/decomposition/host), a native column-pivoted
Householder QR factorization. It keeps existing sparse Newton and compute
paths intact. Advanced interpolation, full DAE integration, higher-level eigen
solvers and new device-resident Phase 3 methods are separate work.

## Phase 3 benchmarks

Measured on Linux/amd64, AMD Ryzen 7 8700F (8 cores / 16 threads), Go 1.24.0.
Median of three benchmark runs, each with a 250 ms minimum benchmark
duration. Work counters are per solve.

| Benchmark | Method | Time/op | Work |
|---|---|---:|---:|
| cos(x) - x, [0,1] | Bisection | 848 ns | 42 evaluations |
| cos(x) - x, [0,1] | Brent | 1,131 ns | 32 evaluations |
| exp(-x²), [0,4], 1e-10 tolerances | Gauss–Kronrod | 3,191 ns | 105 evaluations |
| same integral | Adaptive Simpson | 49,220 ns | 525 evaluations |
| same integral | Romberg | 2,040 ns | 129 evaluations |
| Degree 8 fit, 256 points | Chebyshev / pivoted QR | 238,125 ns | 8 allocations |
| Two-variable nonlinear system | Analytic Newton | 382.7 ns | 4 linear solves |
| same system | Broyden | 593.1 ns | 5 linear solves |

```bash
go test -run '^$' \
  -bench 'Benchmark(CosineFixedPoint|GaussianIntegral|PolynomialFit|NonlinearSystem)$' \
  -benchtime=250ms -count=3 \
  ./algo/numeric/{roots,integration,approximation,nonlinear}
```

Brent used fewer callback evaluations, but interpolation overhead outweighed
that saving for this inexpensive function with strict default interval
convergence. Romberg was fastest on this smooth integral; Gauss–Kronrod
used fewer evaluations and is adaptive to local structure. Broyden saves
Jacobian evaluations, not necessarily total linear solves, and therefore
does not beat exact Newton on a tiny system with a trivial analytic
Jacobian. None of these microbenchmarks is a CPU/GPU speed comparison.
Use workload-specific benchmarks before selecting a solver.

## Validation

```bash
go test -count=1 ./...
go vet ./algo/numeric/...
go test -race -count=1 ./algo/numeric/{roots,integration,polynomial,approximation,nonlinear,linalg/decomposition/host}
```

The phase validation passed all three commands. Numerical tolerances,
rank and conditioning assumptions, ownership and failure semantics are
documented in each method's package.
