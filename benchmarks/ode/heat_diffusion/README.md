# Two-dimensional heat diffusion

The benchmark solves the heat equation on a square plate with fixed zero
temperature at the boundary:

$$\frac{\partial T}{\partial t}=\kappa\left(\frac{\partial^2T}{\partial x^2}+
\frac{\partial^2T}{\partial y^2}\right).$$

A five-point finite difference discretization on an m by m interior grid
produces a coupled ODE system in dimensionless time
\(\tau=\kappa t/\Delta x^2\):

$$\frac{dT_{i,j}}{d\tau}=T_{i-1,j}+T_{i+1,j}+T_{i,j-1}+T_{i,j+1}-4T_{i,j}.$$

Outside neighbors are zero. Flatten the grid to a vector and assemble the
constant Laplacian L in canonical CSR storage, with -4 on the diagonal and
+1 for existing neighbors. The native Go path performs CSR SpMV directly;
compute uses sparse.SpMV or sparse.SpMVAsync; PyTorch uses torch.mv on the
same int32 CSR indices, float64 values and a preallocated output vector.
Matrix assembly and upload are outside timing.

| Grid (interior) | ODE variables | Matrix nonzeros |
| --- | ---: | ---: |
| 2 × 2 | 4 | 12 |
| 64 × 64 | 4,096 | 20,224 |
| 256 × 256 | 65,536 | 326,656 |

## Exact reference

For interior indices i,j=1,...,m, define the lowest-frequency mode
\(u_{ij}=\sin(\pi i/(m+1))\sin(\pi j/(m+1))\) and its highest-frequency
checkerboard counterpart \(v_{ij}=(-1)^{i+j}u_{ij}\).
The nonnegative initial condition is \(T(0)=u+v/4\). The high-frequency
component gives a measurable diffusion transient even as the mesh grows.

With \(\theta=\pi/(2(m+1))\), the two Laplacian eigenvalues are
\(-8\sin^2\theta\) and \(-8\cos^2\theta\). The exact solution of the
**spatially discretized** system is

$$T(\tau)=e^{-8\sin^2\theta\,\tau}u+
\frac14e^{-8\cos^2\theta\,\tau}v.$$

Every backend verifies its warm solve against this independent reference
with maximum absolute error <= 5e-7. The test is not a continuous-PDE spatial
convergence test. All sizes use the same dimensionless integration interval
[0, 0.5], step 1/16, eight fixed RK45 steps. Physical time depends on grid
spacing if a fixed-size physical plate is assumed.

## Run

    python scripts/benchmark_ode.py --workload heat_diffusion --rounds 3 --seconds 0.15 --require-cuda

Go-only:

    go test ./algo/numeric/ode/accelerated -run '^$' -bench '^BenchmarkRK45HeatDiffusion$' -benchmem

## Measured snapshot

[Raw timings and configuration](results.json)

![Heat diffusion benchmark](results.svg)

The timings cover complete solves and are specific to the measured
hardware and CSR implementation. They are not dense matrix or specialized
stencil performance measurements.

### Interpretation of this snapshot

The 256 × 256 asynchronous CUDA solve is approximately 2.17× faster than
PyTorch CUDA on this workstation. The current Compute CPU CSR implementation
is substantially slower than the native direct CSR loop. A separate CPU
profile at 65,536 variables attributed about 94% of CPU samples (inclusive)
to the sparse matrix-vector hot loop, including about 44% flat CPU time in
runtime.duffcopy. This suggests excessive value copying/dispatch around CSR
accessors; optimizing that path requires a separate implementation change.
The 64 × 64 PyTorch CPU timings were unusually high across all three rounds;
the cause was not established and this must not be generalized to other
matrix sizes or thread configurations.
