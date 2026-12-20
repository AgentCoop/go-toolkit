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

## Phase 3: automatic differentiation and resident optimizer updates

```sh
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
  go test -run '^$' -bench '^BenchmarkPhase3' -benchmem -benchtime=100ms -count=3 \
  ./algo/numeric/differentiation/autodiff
```

AMD Ryzen 7 8700F (16 Go scheduler threads), NVIDIA Quadro P2000,
Go 1.24, Linux/amd64. Median of three measurements, milliseconds per operation.
The parameters and gradients for Adam are preallocated, resident, and
deterministically initialized. The native and compute-backed implementations
run identical bias-corrected update equations, including finite-value checks.
The device variants perform compact status readback and wait for parameter
commit; runtime setup, parameter upload, optimizer construction and warm
correctness checks are untimed.

| Adam vector length | Native Go (ms) | Compute CPU (ms) | CUDA (ms) |
| ---: | ---: | ---: | ---: |
| 1,024 | 0.0084 | 0.0596 | 0.0773 |
| 65,536 | 0.5417 | 1.8065 | 0.2169 |
| 1,048,576 | 10.3622 | 11.3329 | 2.9094 |

The reverse-mode tape benchmark uses an N-by-N input, weight matrix,
row bias, affine transformation and mean squared output. It includes creation
of a fresh tape, forward/backward work, finite validation and tape close.
Inputs/weights/bias are resident before timing. No optimizer update or
gradient download is timed. Warm correctness checks compare the primal
loss against an independent native calculation.

| Matrix side N | Compute CPU (ms) | CUDA (ms) | CPU/CUDA speedup |
| ---: | ---: | ---: | ---: |
| 16 | 0.0600 | 0.1250 | 0.48× |
| 64 | 0.7939 | 0.1823 | 4.36× |
| 128 | 5.0222 | 0.4186 | 12.00× |

Dispatch overhead, individual composed kernels, per-tape workspace
allocation and validation are included. Small vectors favor native Go;
larger resident workloads can benefit from CUDA even without optimizer-specific
fusion. These reference measurements are not a claim about all neural
network architectures or devices.

Raw timings and allocation counts: [phase3.txt](phase3.txt).

## Phase 4: end-to-end dense MLP training

```sh
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
  go test -run '^$' -bench '^BenchmarkPhase4TrainStep$' -benchmem -benchtime=100ms -count=3 \
  ./algo/learning/nn
```

Measured on AMD Ryzen 7 8700F (16 Go scheduler threads), NVIDIA Quadro P2000,
Go 1.24 Linux/amd64. Median of three runs. Each step trains a two-affine-layer
MLP with tanh hidden activation, identity output, mean squared error and Adam.
N is batch size; P/H/O are input/hidden/output widths. Datasets, parameters
and optimizer state are initialized and resident before timing. Timed work
included creating/closing the tape in the historical Phase 4 run; current code
resets and reuses a tape. It also includes forward/backward, finite checks, gradient
packing, scalar loss readback and validated parameter commit. Warm checks
verify agreement with the independent host loss and one-step loss decrease.

| Batch N | Architecture | Parameters | Compute CPU (ms) | CUDA (ms) | CPU/CUDA |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | 16 → 32 → 4 | 676 | 0.2342 | 0.4234 | 0.55× |
| 128 | 32 → 64 → 8 | 2,632 | 1.8600 | 0.4582 | 4.06× |
| 512 | 64 → 128 → 16 | 10,384 | 13.4550 | 1.3683 | 9.83× |

On small batches launch, synchronization and tape overhead dominate; larger
dense matrix workloads benefit from CUDA even without specialized neural
network kernels. These timings are for the existing reference FP64 kernels,
not mixed precision, an external framework or a separate native-Go model.

Strict CPU/CUDA integration training also verified:

| Workload | Initial loss | Final loss | Result |
| --- | ---: | ---: | --- |
| Affine regression (7 samples, shuffled batch 3, 100 epochs) | 24.8113 | 6.9647e-13 MSE | Correct affine predictions |
| XOR (2→8→1, tanh, Adam) | 0.743551 | 0.0220269 BCE | 4/4 correct after 55 epochs |
| Three-class classification (6 samples, 2→3, 100 epochs) | 3.79313 | 0.00771851 CE | 6/6 correct |

The above small deterministic training examples are correctness tests, not
held-out generalization or accuracy benchmarks.

Raw timing and allocation counts: [phase4-training.txt](phase4-training.txt).

## Phase 5: tensor autodiff and convolutional training

```sh
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
  go test -run '^$' -bench '^BenchmarkPhase5(RowAD|CNN)$' \
    -benchmem -benchtime=100ms -count=3 ./algo/learning/nn
```

Measured on the same Ryzen 7 8700F (16 Go scheduler threads), Quadro P2000,
Go 1.24 Linux/amd64. Median of three isolated benchmark runs.

RowAD times a reused tape with LayerNorm → stable LogSoftmax → Mean →
Backward (including finite checks), on a pre-resident N-by-C tensor.
Both Float32 and Float64 use the same generic AD engine. CPU partitions
rows and CUDA uses cooperative block reductions for wide rows.

| Shape | Precision | Compute CPU (ms) | CUDA (ms) | CPU/CUDA |
| --- | --- | ---: | ---: | ---: |
| 128 × 256 | Float64 | 1.2976 | 0.5370 | 2.42× |
| 128 × 256 | Float32 | 1.3166 | 0.4035 | 3.26× |
| 512 × 1024 | Float64 | 10.1799 | 3.4608 | 2.94× |
| 512 × 1024 | Float32 | 10.0985 | 3.1830 | 3.17× |

The CNN benchmark measures a complete Float64 Adam step with an 8×8
single-channel sample, valid 3×3 convolution (8 channels), ReLU, 2×2
max pooling (stride 2), 4 dense outputs, and MSE. Data and parameters
are resident, and the tape and static patch maps are warmed.

| Batch | Compute CPU (ms) | CUDA (ms) | CPU/CUDA |
| ---: | ---: | ---: | ---: |
| 8 | 0.3154 | 0.4555 | 0.69× |
| 64 | 2.2818 | 1.6432 | 1.39× |

These are reference implementations. Small CNN batches remain faster on CPU;
materialized patches, launch and metadata overhead limit CUDA speedup.
The FP32 row path is not a full mixed-precision model/optimizer benchmark.
No external framework is included.

A separate deterministic four-sample 2×2 CNN classification correctness
test reduced binary logits loss from 0.811002 to 0.0190575 in 31 steps on
both backends (4/4 correct). This is not a held-out accuracy estimate.

Raw timings and allocation counts: [phase5.txt](phase5.txt).
