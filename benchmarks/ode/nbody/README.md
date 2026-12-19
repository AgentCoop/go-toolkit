# Softened planar N-body gravity

Use unit gravitational constant, total mass 1 and equal masses m_i=1/N.
Softening epsilon=0.1 removes the force singularity. For each body,

$$\dot{\mathbf r}_i=\mathbf v_i,\qquad
\dot{\mathbf v}_i=\sum_j m_j
\frac{\mathbf r_j-\mathbf r_i}{(|\mathbf r_j-\mathbf r_i|^2+\epsilon^2)^{3/2}}.$$

The planar initial condition is an equally spaced regular polygon of radius
one, rotating at the angular speed determined by the softened radial force:

$$\omega^2=\frac1N\sum_{j=1}^{N-1}
\frac{1-\cos(2\pi j/N)}
{(2[1-\cos(2\pi j/N)]+\epsilon^2)^{3/2}}.$$

The exact reference is the initial polygon rotated by omega*t, with
tangential velocities. The actual solver nevertheless evaluates all N²
pairs at every RHS call, including zero self-force. Native Go streams over
pairs with constant auxiliary space. Compute materializes pairwise x/y
differences by GER, evaluates elementwise force weights, and sums by GEMV.
PyTorch also materializes the pairwise matrices using broadcasting and BLAS.
These are equivalent mathematical force evaluations but not identical memory
or launch schedules; no Barnes–Hut approximation is used.

| Bodies | State variables | Pairs per RHS |
| ---: | ---: | ---: |
| 8 | 32 | 64 |
| 64 | 256 | 4,096 |
| 256 | 1,024 | 65,536 |

Eight FP64 RK45 steps of 1/64 integrate to t=1/8; every warm solve must
agree with the circular-motion reference within 5e-7 absolute error.
This is a short-time direct-force benchmark, not an assessment of
long-term energy conservation or symplectic integration.

    python scripts/benchmark_ode.py --workload nbody --require-cuda
    go test ./algo/numeric/ode/accelerated -run '^$' -bench '^BenchmarkRK45NBody$' -benchmem

[Raw results](results.json)

![N-body benchmark](results.svg)
