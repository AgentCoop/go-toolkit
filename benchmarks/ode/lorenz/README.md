# Lorenz system

Integrate independent copies of the classical Lorenz-63 dynamical system:

$$\dot x=10(y-x),\quad \dot y=x(28-z)-y,\quad \dot z=xy-\frac83z.$$

The benchmark uses structure-of-arrays storage (all x, then all y, then
all z). Each trajectory starts near (1,1,1), with deterministic offsets
depending on its index: 0.1(i mod 17)/16, 0.1(i mod 11)/10 and 0.1(i mod 7)/6.
All trajectories use the same equations; they do not interact.

| Trajectories | State variables |
| ---: | ---: |
| 1 | 3 |
| 1,024 | 3,072 |
| 16,384 | 49,152 |

Eight fixed FP64 RK45 steps of 1/128 give a short horizon t=1/16.
Go uses a classical RK4 reference with 256 fine steps; PyTorch independently
uses the same finer integration scheme on CPU. All warm solutions must have
maximum absolute error <= 5e-7. The short horizon avoids treating long-term
chaotic trajectory agreement as a numerical correctness criterion. Compute
uses elementwise products and fused linear combinations on resident vector
slices; both synchronous and asynchronous RHS callbacks execute the same
operations.

    python scripts/benchmark_ode.py --workload lorenz --require-cuda
    go test ./algo/numeric/ode/accelerated -run '^$' -bench '^BenchmarkRK45Lorenz$' -benchmem

[Raw results](results.json)

![Lorenz benchmark](results.svg)
