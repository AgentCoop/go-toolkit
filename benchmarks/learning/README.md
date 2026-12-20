# Phase 1 machine learning benchmarks

Run the deterministic fitting benchmarks:

```sh
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 go test -run '^$' -bench '^BenchmarkPhase1Fit$' -benchmem -benchtime=100ms -count=3 ./algo/learning
```

Both modes exercise the same typed API. The CPU backend uses native Go
kernels; CUDA uses NVIDIA kernels. Runtime/device initialization, dataset
generation and warm correctness checks are untimed. Each timed iteration
includes fitting with host inputs, allocations, explicit transfers where
required, and detached host model outputs. Inference is not measured.

## Initial results

AMD Ryzen 7 8700F (16 Go scheduler threads), NVIDIA Quadro P2000, driver
580.196.11. Median of three Go benchmark measurements, milliseconds per fit.
N is samples, P is features. Smaller is better.

| Algorithm | Size | Compute CPU (ms) | CUDA (ms) | CUDA/CPU time |
| --- | --- | ---: | ---: | ---: |
| Regression | N128P4 | 1.431 | 5.511 | 3.85 |
| Logistic | N128P4 | 0.480 | 2.396 | 4.99 |
| KMeans | N128P4 | 0.053 | 0.162 | 3.09 |
| PCA | N128P4 | 1.669 | 5.554 | 3.33 |
| Regression | N1024P8 | 56.695 | 216.462 | 3.82 |
| Logistic | N1024P8 | 5.068 | 6.832 | 1.35 |
| KMeans | N1024P8 | 0.426 | 0.626 | 1.47 |
| PCA | N1024P8 | 66.660 | 206.765 | 3.10 |

Raw timings and allocation counts: [phase1-fit.txt](phase1-fit.txt).

The current CPU implementations are faster on these workloads. The reference
SVD kernels have limited parallelism; logistic regression reads a scalar
gradient norm each iteration; K-Means transfers a bounded batch of distances
to perform the host assignment and centroid updates. The suite measures
end-to-end fit, not isolated kernel throughput. Small reference workloads
are not evidence of a universal device-speed crossover.
