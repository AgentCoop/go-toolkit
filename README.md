# go-toolkit

Reusable Go data structures and algorithms extracted from the local mesh-master
project for free-spice and other applications. The module is independent of
mesh-master and currently targets Go 1.23.0 or later. Pure Go packages use the standard library; the original tests use Testify.
Optional native compute and media backends use cgo; the WebRTC adapter is
a separate module with its own dependencies.

## Packages

| Package | Purpose | Free-spice use |
|---|---|---|
| [`algo/geometry/spatial`](algo/geometry/spatial/README.md) | Fixed-size vector, matrix, quaternion and 3D transform mathematics | Geometric simulation |
| [`algo/numeric/ode`](algo/numeric/ode/README.md) | Explicit and implicit ODE integration, adaptive steps, stiff systems | Transient state evolution of ODE models |
| [`algo/numeric/ode/accelerated`](algo/numeric/ode/accelerated/README.md) | Compute-backed CPU/CUDA ODE integration and hybrid LAPACK | Device-resident transient numerical work |
| [`algo/learning`](algo/learning/README.md) | Machine learning: preprocessing, evaluation, linear models, K-Means, PCA, neighbors, Bayes, trees, ensembles, SVM, density | — |
| [`algo/learning/nn`](algo/learning/nn/README.md) | Resident MLP, CNN, recurrent and attention layers, training and checkpoints | — |
| [`algo/numeric/differentiation/autodiff`](algo/numeric/differentiation/autodiff/README.md) | Forward/reverse automatic differentiation; resident CPU/CUDA reverse tape | — |
| [`algo/optimization/stochastic`](algo/optimization/README.md) | Native and compute-backed SGD, momentum, AdaGrad, RMSProp, Adam/AdamW | — |
| [`algo/bitwise`](algo/bitwise/README.md) | Generic bitwise algorithms, packed fields, rank/select, mask enumeration, Gray and Morton encodings | — |
| `algo/graphs/topsort` | Directed dependency graphs, topological order, cycle checks, weighted edges | Parameter/function/subcircuit dependency analysis |
| `ds/heap` | Stable binary heap, indexed handles, updates and removal | Breakpoints, digital event scheduling, priority-based algorithms |
| [`ds/uid`](ds/uid/README.md) | Concurrent integer sequences, sparse ID pools, generation-aware leases, UUIDv4/v7 | Entity and session identifiers |
| `ds/set` | Concurrent generic set | Dependency sets, deduplication, work tracking; use plain maps for local hot paths |
| `patterns/registry` | Concurrent key/value registry with optional overriding | Shared function/model/schema registries |
| [`patterns/cor`](patterns/cor/README.md) | Concurrent keyed chain of responsibility, dependency ordering, reusable execution plans | Middleware, validation, packet processing |
| [`patterns/middleware`](patterns/middleware/README.md) | Bidirectional request/response middleware on one dependency graph | Transport layers, logging, authentication and payload transformation |
| `lang/funcopt` | Typed functional options | Graph and registry configuration |
| `lang/slice` | Generic transformations, checked conversion and literal delimiter parser | Compiler collections, indexed extraction, configuration parsing |
| `lang/str` | Unicode-aware string utilities and edit distance | Identifier normalization, text processing and diagnostic suggestions |
| `lang/di` | Typed factory-based dependency container | Application composition and scoped simulation services |
| `ds` | Shared comparable-key contract | Keyed heap constructors |
| [`media`](media/README.md) | Video frames, conversion, native encoding, stream scheduling, IVF | — |
| [`network/serial`](network/adapter/serial/README.md) | Linux serial devices as concurrent net.Conn byte streams | Absolute deadlines, cancellation, typed options |
| [`network/webrtc`](network/webrtc/README.md) | Optional nested module: RTP video and WebRTC data channels | — |

Graph edges are **prerequisite -> dependent**: `AddDependency(A,B)` means A
must precede B. For compatibility with mesh-master, `Dependencies(A)`
returns outgoing neighbors and `Dependents(B)` returns incoming neighbors.
Graphs and heaps are externally synchronized; set, registry, chains and middleware are concurrent.
Graph snapshots are detached; weighted values and heap elements are shallow
copies. Set algebra reads separate snapshots, not a simultaneous atomic
snapshot of two sets. Set Acquire callbacks must not reenter the set.

See [algo/README.md](algo/README.md) for the algorithm catalog and package organization. Reserved directories are not implemented packages.
See [ds/matrix/README.md](ds/matrix/README.md) for the planned matrix storage formats.
See [compute/README.md](compute/README.md) for the proposed hardware-independent execution backend.

## Machine learning examples

- [SMS spam classification](examples/learning/spam/README.md): train and evaluate a text classifier on CPU or CUDA, compare to multinomial Naive Bayes, and save/load a trained model for new messages.

## Public API design

Constructors return concrete pointers: Registry, Chain, Middleware, Set, Heap, Graph and
WeightedGraph, Container and Scope. Consumers may define their own interfaces for the operations
they need. The library retains only narrow input contracts used by its
algorithms and factories (topsort.DirectedGraph, set.Elements, di.Resolver,
cor.ElementHandler, middleware.ElementInterface), plus generic type constraints
such as ds.ComparableItem. Graph and weighted graph Clone/Merge preserve their
concrete types; Merge accepts graphs of the same type.

Functional options are typed: funcopt.Option[T] is func(*T), and
funcopt.Apply(&config, opts...) applies them in order. Existing option
helpers such as registry.Options{}.WithSafeLookup() and
topsort.AddDependencyOptions{}.WithLoose() still work.

## Example

```go
g := topsort.NewGraph[string]()
_ = g.AddNode("A")
_ = g.AddNode("B")
_ = g.AddDependency("A", "B")
order, err := g.TopologicalSort()
```

See [lang/di](lang/di/README.md) for the redesigned dependency container,
its lifecycle policies and examples. See [lang/slice](lang/slice/README.md)
for slice utilities and migration notes. See [lang/str](lang/str/README.md)
for string utilities and Unicode behavior.

## Verification

The repository-wide runner requires Python 3.9+ and Go. It runs from the
repository root regardless of your current working directory. See the
[scripts README](scripts/README.md) for the full CLI reference, profile
semantics, CI usage and extension guide.

```sh
# All ordinary Go tests (also the default profile).
python3 scripts/test.py unit

# All correctness profiles, including strict CUDA and PTX validation.
python3 scripts/test.py all

# General correctness profiles for selected packages only.
python3 scripts/test.py all --package ./algo/... --package ./ds/...

# Run multiple individual profiles for any package.
python3 scripts/test.py unit race vet --package ./lang/di

# Require a physical CUDA device or all supported PTX variants.
python3 scripts/test.py cuda
python3 scripts/test.py cuda-jit

# Run any Go package's benchmarks separately.
python3 scripts/test.py benchmark --package ./ds/heap --benchtime 200ms --bench-count 3
python3 scripts/test.py benchmark --package ./compute/backend/cuda --benchmark-require-gpu
```

| Profile | Scope and behavior |
|---|---|
| `unit` | Go tests, including integration tests when available; uncached |
| `race` | Go tests with the race detector; requires CGO and a supported toolchain |
| `cpu` | Go tests with CGO disabled (no native CUDA backend) |
| `vet` | Go static analysis |
| `cuda` | Dedicated CUDA package tests; physical GPU required |
| `cuda-jit` | Dedicated CUDA tests with the JIT cache disabled; requires GPU, graph capture, warp PTX and numerical PTX support |
| `generator` | Python PTX generation tests, no CUDA toolkit required |
| `benchmark` | Go benchmarks only, with allocation metrics; optional strict GPU requirement |
| `all` | All correctness profiles, excluding benchmarks; with an explicit package scope, runs only the four general profiles |

Package patterns are repeatable with `-p` or `--package` and default to
`./...`. They apply to the general Go profiles and benchmarks, while
explicitly requested CUDA and generator profiles retain their dedicated
scope. Ordinary and CPU-only profiles do not require a GPU; the strict CUDA
profiles are intended for compatible hardware and drivers.

The runner streams each command's output and prints a timing and pass/fail
summary. It returns a nonzero exit status if any profile fails, continues
through all selected profiles by default, and supports `--fail-fast` and
`--dry-run`. Benchmarks default to 100ms and one repetition; use
`--bench REGEXP` to filter individual benchmarks.

To test the runner itself without Go or CUDA:

```sh
python3 -m unittest discover -s scripts -p test_runner.py
```

The underlying Go commands remain available directly:

```sh
go test ./...
go test -race ./...
go vet ./...
```

## Local integration

When ready to consume the library from free-spice, set a suitable Go version
in that project's module, then use a local module requirement and replacement:

```sh
go mod edit -go=1.24.0
go mod edit -require=go-toolkit@v0.0.0 -replace=go-toolkit=../go-toolkit
```

Add the actual import before running `go mod tidy`. Free-spice currently uses the local replacement. The local module name can be changed to a canonical
remote path when a hosting location is chosen.

## Provenance and scope

Source: mesh-master/mesh-master, commit
`f135efe4860451182231911c04a1e1df3485f240`.
Selected Go files and original tests were copied from the local working tree;
no selected source directories had uncommitted changes at extraction.
The source project is unchanged. No license was found at its root, so no
redistribution license is assumed or assigned here. Review ownership and
licensing before publishing.

Extraction fixes: deterministic graph snapshots, node removal bookkeeping,
missing endpoint registration in loose mode, safe weighted merge and weight
cleanup, set algebra without cross-set locking or concrete assertions,
atomic set acquisition, and registry atomic duplicate registration and safe
Find/TryRegister operations (including nil interface values).

Networking, databases, FFI, distributed-job infrastructure, rate limiting,
random ID allocation and fixed-width integer arithmetic are deliberately
not extracted. The context-aware list has lost-wakeup/cancellation issues,
and the memoizer has reset-generation issues; neither is needed for the
initial semantic compiler. Do not copy them into production unchanged.
