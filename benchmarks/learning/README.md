# Machine learning benchmarks

## Phase 1: compute-backed fits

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

## Phase 2: classical native CPU models

```sh
go test -run '^$' -bench '^BenchmarkPhase2$' -benchmem -benchtime=100ms -count=3 ./algo/learning
```

Measured on AMD Ryzen 7 8700F (16 Go scheduler threads), Go 1.24 on Linux/amd64.
Median of three measurements per configuration. N is training samples, P is
features (8), and the inference batch contains 32 query rows drawn from the
training data. Data contains two synthetic, well-separated Gaussian groups;
targets for boosting are averages of the eight features.
Dataset generation and warm fit/prediction checks are outside the timed loops.
Fit includes allocations, model ownership copies and all training. Prediction
includes result allocation and validation. KDE prediction measures log-density
evaluation; other rows measure `Predict`. These are timings, not accuracy
comparisons or GPU measurements.

KNN has K=5, forests use 32 CART trees and identical bootstrap seeds, boosting
uses 32 stages, SVM uses an RBF kernel, KDE bandwidth is 0.5, and GMM uses two
components with three seeded restarts. Other settings use package defaults.

| Algorithm | N128 fit (ms) | N128 predict 32 (µs) | N1024 fit (ms) | N1024 predict 32 (µs) |
| --- | ---: | ---: | ---: | ---: |
| KNN | 0.0026 | 413.88 | 0.0169 | 3085.00 |
| Gaussian Naive Bayes | 0.0054 | 10.85 | 0.0406 | 10.95 |
| CART | 0.0664 | 0.52 | 1.0674 | 0.52 |
| Random Forest (1 worker) | 1.5753 | 23.24 | 11.6979 | 23.06 |
| Random Forest (auto workers) | 0.3324 | 23.11 | 1.5368 | 22.85 |
| Gradient boosting regression | 7.3279 | 18.08 | 104.4926 | 18.45 |
| RBF SVM | 0.3174 | 13.04 | 15.5150 | 20.97 |
| Gaussian KDE | 0.0017 | 71.74 | 0.0110 | 565.62 |
| Diagonal GMM | 0.5636 | 11.08 | 4.0877 | 11.12 |

Parallel forests reduced fitting time by 4.74× at N128 and
7.61× at N1024 with the same model seeds and probabilities.
The exact KNN and KDE fits mainly copy input data, but inference scans all
training samples. RBF SVM constructs an O(N²) Gram matrix. These are natural
candidates for batched distance/score kernels and accelerator integration;
GPU acceleration has not yet been implemented for Phase 2.

Raw timings and allocation counts: [phase2-native.txt](phase2-native.txt).
