# Repository scripts

Python utilities for developing, validating and benchmarking any package in
`go-toolkit`. The test runner is repository-wide; CUDA and PTX validation are
specialized profiles rather than requirements for ordinary package development.

| Script | Purpose |
| --- | --- |
| [test.py](test.py) | Run one or more test, analysis or benchmark profiles |
| [test_runner.py](test_runner.py) | Unit tests for the runner itself |

## Requirements

- Python 3.9 or later; the scripts use only the standard library.
- Go 1.23 or later, available on `PATH`, for Go profiles.
- A supported Go race-detector platform and C toolchain for `race`.
- A working NVIDIA driver, native CUDA support (Linux/amd64 with CGO), and a
  compatible device for the strict CUDA profiles. The CUDA toolkit is not
  required to run tests or the PTX generator unit tests.

The runner resolves the repository root relative to its own file and runs
every command from there, regardless of the caller's working directory. All Go
package patterns are relative to the repository root unless they are import
paths.

## Quick start

From the repository root:

```sh
# Ordinary Go tests across the entire module (default profile).
python3 scripts/test.py

# All correctness profiles, including strict GPU and PTX validation.
python3 scripts/test.py all

# General correctness profiles for one or more package subtrees.
python3 scripts/test.py all -p ./algo/... -p ./ds/...

# Select individual checks for a package.
python3 scripts/test.py unit race vet -p ./lang/di

# Discover all command-line options.
python3 scripts/test.py --help
```

## Test profiles

| Profile | Scope | Behavior |
| --- | --- | --- |
| `unit` | Selected Go packages | Runs tests with `-count=1`; CUDA hardware tests may skip if unavailable |
| `race` | Selected Go packages | Enables the Go race detector and CGO; no GPU required |
| `cpu` | Selected Go packages | Disables CGO, including the native CUDA backend |
| `vet` | Selected Go packages | Runs `go vet` |
| `cuda` | `compute/backend/cuda` | Requires a physical CUDA device and basic PTX execution |
| `cuda-jit` | `compute/backend/cuda` | Requires GPU, CUDA graph support, warp and numerical PTX; disables CUDA's JIT cache |
| `generator` | CUDA PTX Python generator tests | Runs Python unit tests, including portable output and compatibility checks; does not compile PTX with NVCC |
| `benchmark` | Selected Go packages | Runs Go benchmarks with allocation statistics; excludes ordinary tests |
| `all` | See below | Expands into correctness profiles only; never includes benchmarks |

### Package selection and the `all` profile

The repeatable `-p` / `--package` option applies to `unit`, `race`, `cpu`,
`vet` and `benchmark`. Without it, those profiles use `./...`.

`all` without `--package` expands to the seven correctness profiles:
`unit`, `race`, `cpu`, `vet`, `cuda`, `cuda-jit`, `generator`.

Supplying any `--package` option, including `--package ./...`, limits the
`all` expansion to `unit`, `race`, `cpu`, and `vet`. Dedicated CUDA and
generator checks can still be requested by name; they always use their own
fixed scope.

```sh
# CI without a GPU (race still requires a C toolchain).
python3 scripts/test.py all -p ./...

# Native CUDA disabled entirely; useful for a pure-Go configuration.
python3 scripts/test.py cpu

# General validation for compute, plus explicit hardware and generator checks.
python3 scripts/test.py all cuda cuda-jit generator -p ./compute/...
```

Profiles execute sequentially in the requested order. Duplicate profiles are
removed after expanding `all`.

## CUDA checks

```sh
python3 scripts/test.py cuda
python3 scripts/test.py cuda-jit
python3 scripts/test.py generator
```

The `cuda` profile requires working hardware and a compatible baseline PTX
implementation; optional capabilities can still be skipped. Use `cuda-jit`
when all current capabilities must be verified, including:

- Baseline vector and reduction PTX (ISA 6.0 / SM 5.0).
- Warp-shuffle reduction PTX (ISA 7.0 / SM 6.0).
- Extended numerical PTX (ISA 8.8 / SM 5.0, CUDA Driver API 12.9 or later).
- Native graph capture and replay.

The strict profile forces the following environment settings:

| Environment variable | `cuda` | `cuda-jit` |
| --- | --- | --- |
| `CGO_ENABLED` | `1` | `1` |
| `CUDA_REQUIRE_GPU` | `1` | `1` |
| `CUDA_REQUIRE_GRAPH` | unset | `1` |
| `CUDA_REQUIRE_WARP_PTX` | unset | `1` |
| `CUDA_REQUIRE_NUMERICAL_PTX` | unset | `1` |
| `CUDA_CACHE_DISABLE` | unset | `1` |

Before each profile, the runner clears the CUDA requirement and cache flags
listed above, then applies the profile's own overrides. Other environment
settings, such as `CUDA_VISIBLE_DEVICES`, are inherited. `CGO_ENABLED` is
forced for `race`, `cpu`, and strict CUDA profiles, and otherwise inherited.
An unavailable required capability causes the corresponding tests to fail
rather than skip. Ordinary profiles do not require a GPU.

For PTX generation, compiler setup and driver compatibility details, see
the [CUDA backend README](../compute/backend/cuda/README.md).

## Benchmarks

Benchmarks are explicitly selected, not part of `all`. They invoke
`go test -run '^$' -bench REGEXP -benchmem` with the chosen package patterns.
The default benchmark regex is `.` (all benchmarks), duration is `100ms`,
and repetition count is `1`.

```sh
# Benchmark any data structure or algorithm.
python3 scripts/test.py benchmark -p ./ds/heap \
    --bench '^BenchmarkHeapInsertExtract$' --benchtime 200ms --bench-count 3

# Run every benchmark in a package.
python3 scripts/test.py benchmark -p ./compute/ops/vector

# Compare CPU and CUDA vector backends on actual hardware.
python3 scripts/test.py benchmark -p ./compute/backend/cuda \
    --bench '^BenchmarkVectorBackends$' --benchmark-require-gpu \
    --benchtime 100ms --bench-count 3
```

Without `--benchmark-require-gpu`, CUDA benchmarks can skip when no GPU is
available. With it, selected CUDA benchmarks that check the hardware
requirement fail rather than skip if the GPU is unavailable. The flag does
not require CUDA when benchmarking unrelated packages or selecting only
benchmarks that do not exercise CUDA. For CPU-only benchmarking, use
`CGO_ENABLED=0` without this flag.

The Go benchmark output reports metrics such as `ns/op`, `B/op` and
`allocs/op`, plus operation-specific metrics where implemented. These are
distinct from the runner's wall-clock profile durations. Use longer durations
and repeated runs for reliable comparisons on a quiet system.

## Command-line reference

| Option | Meaning | Default |
| --- | --- | --- |
| `PROFILE ...` | One or more profile names | `unit` |
| `-p`, `--package PATTERN` | Go package selector; repeatable | `./...` |
| `--dry-run` | Display commands without executing them | off |
| `--fail-fast` | Stop after the first failed profile | off |
| `--bench REGEXP` | Benchmark name filter | `.` |
| `--benchtime DURATION` | Benchmark duration or fixed iteration count, e.g. `1s` or `10x` | `100ms` |
| `--bench-count N` | Positive number of benchmark repetitions | `1` |
| `--benchmark-require-gpu` | Fail selected CUDA benchmarks on missing GPU | off |
| `-h`, `--help` | Print help | — |

```sh
python3 scripts/test.py all --dry-run
python3 scripts/test.py unit race -p ./lang/... --fail-fast
```

## Output and CI integration

Each command's output streams directly to the terminal. The final summary
includes each profile's elapsed time, pass/fail status and total number of
successful profiles. Commands run directly through Python's subprocess API;
no shell wrappers are needed.

| Exit status | Meaning |
| --- | --- |
| `0` | All requested profiles passed, or dry run completed |
| `1` | At least one profile failed or could not start |
| `2` | Invalid command-line arguments |
| `130` | Interrupted by the user |

By default, failures do not prevent subsequent profiles from running. With
`--fail-fast`, any remaining profiles are marked `NOT RUN` in the summary.
An upstream CI task can rely on the runner's nonzero exit status without
parsing its output.

## Maintaining the runner

A profile is represented by a `Step`: a name, an argument tuple and
environment overrides. To add a profile:

1. Register its name in `GENERAL_PROFILES` (package-scoped correctness) or
   `SPECIAL_PROFILES` (dedicated correctness). Profiles excluded from
   `all` belong only in the extended `PROFILES` collection.
2. Define its command and environment in `build_steps()`.
3. Update the CLI help, this README and the runner tests.
4. Verify the resulting command using `--dry-run`.

The runner itself has unit tests for profile expansion, package scoping,
CUDA environment isolation, benchmark arguments, failure propagation and
dry-run behavior:

```sh
python3 -m unittest discover -s scripts -p test_runner.py -v
```

These tests mock process execution and require neither Go nor CUDA.

## Cross-language ODE benchmark

Use [benchmark_ode.py](benchmark_ode.py) from a PyTorch environment to run the
native Go, synchronous and asynchronous compute CPU/CUDA, and eager PyTorch
ODE workloads. Choose heat_diffusion (default), exponential, lorenz,
reaction_diffusion, nbody, robertson, or all with --workload. Robertson uses backward Euler;
the other workloads use RK45.
See [benchmark methodology and setup](../benchmarks/ode/README.md). Run

```sh
python scripts/benchmark_ode.py --workload heat_diffusion --rounds 3 --seconds 0.15 --require-cuda
```

The runner creates a JSON report and a logarithmic SVG latency chart in
benchmarks/ode/<workload>/. Use --output-dir for another location (a parent
directory for --workload all).
