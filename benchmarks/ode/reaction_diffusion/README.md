# Gray–Scott reaction diffusion

The benchmark solves a spatially coupled nonlinear two-species model:

$$\dot u=D_u L u-uv^2+F(1-u),\qquad
\dot v=D_v L v+uv^2-(F+k)v.$$

The dimensionless coefficients are D_u=0.16, D_v=0.08, F=0.035 and k=0.065.
L is the periodic five-point discrete Laplacian with unit grid spacing
and -4 on the diagonal. The state stores u followed by v in two contiguous
fields. Initialize the central square (indices m/4 to 3m/4, exclusive at
the upper bound) to u=0.5,v=0.25, and the exterior to u=1,v=0.

| Grid | State variables |
| --- | ---: |
| 4 × 4 | 32 |
| 64 × 64 | 8,192 |
| 128 × 128 | 32,768 |

The benchmark uses eight fixed FP64 RK45 steps of 0.125 (t=1).
Native Go uses direct CSR row traversal, compute uses SpMV/SpMVAsync and
elementwise product/linear combination kernels, and PyTorch uses sparse
CSR mv and pointwise operations. Every warm solve is verified against an
independent finer classical RK4 solution (128 steps), with absolute error
<= 5e-7. The operator, RHS scratch and reference are constructed outside
the timed solve. This short-time test measures integration, not long-term
pattern formation or spatial mesh convergence.

    python scripts/benchmark_ode.py --workload reaction_diffusion --require-cuda
    go test ./algo/numeric/ode/accelerated -run '^$' -bench '^BenchmarkRK45ReactionDiffusion$' -benchmem

[Raw results](results.json)

![Reaction diffusion benchmark](results.svg)
