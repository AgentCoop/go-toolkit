# go-toolkit

Reusable Go data structures and algorithms extracted from the local mesh-master
project for free-spice and other applications. The module is independent of
mesh-master and currently targets Go 1.23.0 or later. Production packages depend only
on the Go standard library; the original tests use Testify.

## Packages

| Package | Purpose | Free-spice use |
|---|---|---|
| `algo/graphs/topsort` | Directed dependency graphs, topological order, cycle checks, weighted edges | Parameter/function/subcircuit dependency analysis |
| `ds/heap` | Stable binary heap, indexed handles, updates and removal | Breakpoints, digital event scheduling, priority-based algorithms |
| `ds/set` | Concurrent generic set | Dependency sets, deduplication, work tracking; use plain maps for local hot paths |
| `patterns/registry` | Concurrent key/value registry with optional overriding | Shared function/model/schema registries |
| `lang/funcopt` | Typed functional options | Graph and registry configuration |
| `lang/slice` | Generic transformations, checked conversion and literal delimiter parser | Compiler collections, indexed extraction, configuration parsing |
| `lang/str` | Unicode-aware string utilities and edit distance | Identifier normalization, text processing and diagnostic suggestions |
| `lang/di` | Typed factory-based dependency container | Application composition and scoped simulation services |
| `ds` | Shared comparable-key contract | Keyed heap constructors |

Graph edges are **prerequisite -> dependent**: `AddDependency(A,B)` means A
must precede B. For compatibility with mesh-master, `Dependencies(A)`
returns outgoing neighbors and `Dependents(B)` returns incoming neighbors.
Graphs and heaps are externally synchronized; set and registry are concurrent.
Graph snapshots are detached; weighted values and heap elements are shallow
copies. Set algebra reads separate snapshots, not a simultaneous atomic
snapshot of two sets. Set Acquire callbacks must not reenter the set.

See [algo/README.md](algo/README.md) for the planned algorithm catalog and package organization. Reserved directories are not implemented packages.
See [ds/matrix/README.md](ds/matrix/README.md) for the planned matrix storage formats.
See [compute/README.md](compute/README.md) for the proposed hardware-independent execution backend.

## Public API design

Constructors return concrete pointers: Registry, Set, Heap, Graph and
WeightedGraph, Container and Scope. Consumers may define their own interfaces for the operations
they need. The library retains only narrow input contracts used by its
algorithms and factories (topsort.DirectedGraph, set.Elements, di.Resolver), plus generic type constraints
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
