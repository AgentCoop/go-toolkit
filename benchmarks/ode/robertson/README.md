# Robertson stiff chemical kinetics

Use the three-species stiff reaction system:

$$\dot a=-0.04a+10^4bc,\quad
\dot b=0.04a-10^4bc-3\cdot10^7b^2,\quad
\dot c=3\cdot10^7b^2.$$

Initial concentrations are (1,0,0). Because the fast transient makes a
large-step explicit benchmark inappropriate, this workload uses **32 fixed
backward-Euler steps** of 1/32, t=1, with damped Newton and the analytic
3-by-3 Jacobian. Absolute and relative tolerances are 1e-12 and 1e-8; the
weighted residual threshold is 0.01, with at least one Newton correction
for nonzero residual, maximum 20 corrections and 8 backtracks.

The native solver uses a native dense linear solve, compute uses device
linear algebra, and PyTorch uses torch.linalg.solve. The compute implicit
solver is currently synchronous: **no CPUAsync or CUDAAsync series** is
reported for this workload. One three-variable system is intentionally
measured rather than pretending that the current dense implicit solver
has an efficient batched stiff-system implementation.

A separately coded classical RK4 reference uses 16,384 fine steps
(timestep 1/16384, stable for this specific interval). The warm solution
must agree within 5e-4 absolute error, preserve total concentration within
1e-8, and keep concentrations nonnegative. The larger global error bound
reflects the first-order fixed-step integration method, not the Newton
residual tolerance. Go regression tests also compare resident and native
backward-Euler outputs within 1e-8.

    python scripts/benchmark_ode.py --workload robertson --require-cuda
    go test ./algo/numeric/ode/accelerated -run '^$' -bench '^BenchmarkBackwardEulerRobertson$' -benchmem

[Raw results](results.json)

![Robertson benchmark](results.svg)
