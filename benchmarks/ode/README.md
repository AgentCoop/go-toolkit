# ODE benchmarks

The cross-language runner compares native Go, strict and asynchronous
Compute CPU/CUDA, and eager PyTorch CPU/CUDA on the same numerical problem.
Each workload has its own directory, specification and measured reports.

| Workload | Main numerical capability | Status |
| --- | --- | --- |
| [Exponential](exponential/) | Independent scalar ODEs; dispatch overhead | Implemented |
| [Heat diffusion](heat_diffusion/) | Coupled ODEs; sparse matrix-vector multiplication | Implemented (default) |
| [Lorenz](lorenz/) | Nonlinear chaotic systems | Implemented |
| [Reaction diffusion](reaction_diffusion/) | Nonlinear spatially coupled systems | Implemented |
| [N-body](nbody/) | Pairwise forces and reductions | Implemented |
| [Robertson](robertson/) | Stiff kinetics and implicit integration | Implemented |

Run from the repository root with a Python environment containing PyTorch:

    python scripts/benchmark_ode.py --workload heat_diffusion --rounds 3 --seconds 0.15 --require-cuda
    python scripts/benchmark_ode.py --workload exponential --rounds 3 --seconds 0.15 --require-cuda
    python scripts/benchmark_ode.py --workload lorenz --require-cuda
    python scripts/benchmark_ode.py --workload reaction_diffusion --require-cuda
    python scripts/benchmark_ode.py --workload nbody --require-cuda
    python scripts/benchmark_ode.py --workload robertson --require-cuda

To run the entire suite sequentially:

    python scripts/benchmark_ode.py --workload all --require-cuda

The runner defaults to heat_diffusion and stores results.json and results.svg
under benchmarks/ode/<workload>/. --output-dir overrides that location;
for --workload all it is a parent directory.
--threads configures GOMAXPROCS and PyTorch intra-op thread count; the default
is the CPU affinity count. --require-cuda requires actual GPU execution on
both Go and PyTorch. Omit it for CPU-only runs. The runner does not fabricate
missing measurements.

The first five workloads use float64 fixed-step Dormand–Prince RK45 with
eight steps. Robertson uses 32 fixed backward-Euler steps with damped Newton
and an analytic Jacobian. Since the current implicit solver is synchronous,
Robertson has five backend series instead of seven. Workload-specific state
dimensions, timestep, operator and reference are documented separately.
The timing includes solve workspace
allocation, all numerical stages, validation, synchronization and cleanup.
Problem assembly, RHS-specific scratch allocation, input/operator upload,
initialization warm-up, reference construction and final readback are outside
the measured interval. There is no accepted-state history.

For the explicit workloads, strict compute and PyTorch execute the full
tableau; async compute uses
stream-ordered validation and FSAL reuse. Comparisons are of complete solves,
not equal launch counts or individual kernel throughput. Performance depends
on the workload, method and hardware.

The existing Quadro P2000 environment and setup instructions are described
in [exponential](exponential/#pytorch-on-older-nvidia-gpus). Measured snapshots
and specifications are available in each workload directory.
