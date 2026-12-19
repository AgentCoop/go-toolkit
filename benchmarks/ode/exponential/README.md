# Exponential growth benchmark

Run the benchmark from the repository root using a Python environment with
PyTorch installed. The runner invokes the Go benchmark and implements the
same fixed-step Dormand–Prince RK45 tableau using eager PyTorch tensor
operators. Both CPU and NVIDIA GPU PyTorch are included when available.

```sh
python scripts/benchmark_ode.py --workload exponential --rounds 3 --seconds 0.15 --require-cuda
```

The runner writes:

- results.json — hardware/software metadata, configuration, per-round
  timings, medians and ranges.
- results.svg — logarithmic timing chart and a numerical median table.

Reports default to benchmarks/ode/exponential/. Use --output-dir to save runs in another directory. Use --threads to set the
same GOMAXPROCS and PyTorch intra-op thread count; the default is the number
of CPUs available to the process. The default makes no claim that both
runtimes schedule their CPU kernels identically.

## Measured snapshot

The included [raw results](results.json) and chart were generated on the
Ryzen 7 8700F / Quadro P2000 workstation. The numbers are a measured snapshot,
not performance guarantees for other machines.

![RK45 backend benchmark, logarithmic time scale](results.svg)

## Workload

| Parameter | Value |
| --- | --- |
| Problem | y'=y, every state component initially 1 |
| Integrator | Fixed-step Dormand–Prince RK45, high-order formula |
| Precision | float64 |
| Duration and step | 0 to 1, h=0.125 (eight steps) |
| State counts | 4, 4096, 65536 |
| Backends | Native Go, strict and async Compute CPU/CUDA, PyTorch CPU/CUDA |
| PyTorch execution | Eager, inference_mode; no autograd, compilation or torchdiffeq |
| Correctness | Warm-up solution checked against exp(1) |

Time is elapsed wall-clock time per complete solve including workspace
allocation, initialization, all integration stages, finite-value checks,
scalar synchronizations and workspace cleanup. Initial input upload,
module/library warm-up and final download are excluded. Results are
device-resident on the GPU; the benchmark does not include accepted-step
history. Each backend uses its normal memory allocator; the CUDA caches
are warmed outside the timed interval. The PyTorch implementation performs
one infinity-norm scalar check per stage input and derivative. Strict compute
does the equivalent finite-value validation. Async compute defers checks to
the trial boundary, uses fused stage validation, and exploits the
Dormand–Prince FSAL property (49 instead of 56 RHS calls across eight steps).
It still checks every new stage/derivative and rejects nonfinite trials.
The async series demonstrates solver optimization rather than equal counts
of individual kernel calls; the strict series is the like-for-like callback
baseline.

This is a fixed-step solver/dispatch overhead benchmark, not a general
comparison of the frameworks' tensor throughput. Faster results for
larger state counts are workload- and hardware-specific. Do not treat
these measurements as performance of cuBLAS, TorchScript, torch.compile,
torchdiffeq, or a full circuit simulator. For kernel throughput, use
separate BLAS benchmarks.

## PyTorch on older NVIDIA GPUs

Use a wheel that supports the target GPU's compute capability. For the
Quadro P2000 (Pascal), a Python 3.12 environment with the pinned CUDA 11.8
PyTorch 2.7.1 build is used for this benchmark snapshot. On newer hardware
another compatible build may be preferable. The runner performs an actual
GPU smoke operation, and --require-cuda refuses incomplete CUDA comparisons.

Example isolated environment (does not modify the system Python):

```sh
python3.12 -m venv --without-pip ~/.cache/go-toolkit/ode-torch-cu118
python3 -m pip --python ~/.cache/go-toolkit/ode-torch-cu118/bin/python \
    install --index-url https://download.pytorch.org/whl/cu118 'torch==2.7.1+cu118'
~/.cache/go-toolkit/ode-torch-cu118/bin/python scripts/benchmark_ode.py \
    --rounds 3 --seconds 0.15 --require-cuda
```

For a CPU-only environment, install a compatible CPU PyTorch build and omit
--require-cuda. The report never fabricates absent backend measurements.
