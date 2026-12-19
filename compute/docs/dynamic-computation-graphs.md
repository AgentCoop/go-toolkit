# Dynamic computation graph design

Status: first release implemented. The generic graph containers, region
access model, immutable DAG builder, compiler, and single-device multi-lane
executor are available in [compute/graph](../graph/README.md). Existing execution,
plan, stream, typed operations and CUDA graph APIs remain available. Future
optimizations are explicitly identified below.

## Motivation

A kernel invocation describes one operation; a stream describes a total order
of submissions. A computation graph describes the partial order of several
operations. It exposes independent work and makes the data and ordering
dependencies visible before scheduling. This enables scheduling, profiling,
workspace planning and optional backend lowering without making numerical
algorithms depend on a particular GPU driver.

For example, the two products in (A x + b) * (C y + d) can run independently
before the final elementwise multiplication joins both branches. A graph may
schedule them concurrently, but does not guarantee faster execution: CPU
parallel kernels may oversubscribe cores and GPU kernels may saturate shared
compute or bandwidth. A single stream remains a valid execution strategy.

Dynamic means Go code constructs the graph at runtime based on shapes,
algorithm choices, sparsity, and observed data. Each built graph is an
immutable finite DAG for one submission or reusable phase. Branches or loops
whose predicates require computed host-visible values are expressed as
successive phases built/replayed by the numerical algorithm. Device-resident
scalars can feed subsequent kernels without a host boundary when an existing
operation accepts them. This is not a request for a cyclic graph, automatic
differentiation, lazy interception of ordinary Go operations, or a full tensor
compiler.

## Existing foundations

- [compute.Execution](../execution.go): exact opened device, dispatch registry,
  and deterministic option.
- [compute.Stream](../stream.go): ordered asynchronous admission;
  Record and WaitEvent order work across streams on the same opened device.
- [compute/plan](../plan/plan.go): an immutable sequence of submission
  callbacks for a single queue, not a dependency graph.
- [compute/dispatch](../dispatch/operation.go): strongly typed operation
  identity and backend selection.
- [compute/view](../view/alias.go): typed shape/stride/storage and alias
  checking; CPU views may borrow different slices of the same backing array.
- [CUDA VectorGraph](../backend/cuda/graph.go): optional native executable
  graph for a fixed AXPY/Scale sequence, not a generic computation DAG.
- [algo/graphs/topsort](../../algo/graphs/topsort): existing generic graph
  storage and Kahn topological sort. Reuse rather than duplicate it.

## Package boundaries

```text
algo/numeric/{linalg,nonlinear,ode,dae,...}
    | build/replay graph phases
    v
compute/graph                     [computation semantics and execution]
    |-- compute/ops/*             [typed command adapters]
    |-- compute/view              [resource/access footprints]
    |-- compute/dispatch          [existing typed kernel selection]
    |-- compute                   [execution, stream, event, buffer]
    |-- ds/graph                   [generic graph storage]
    |-- algo/graphs/topsort        [generic topological algorithm]
    |-- algo/scheduling            [generic DAG list scheduler]
    v
compute/backend/{cpu,cuda,...}      [kernels and optional native lowering]
```

Suggested structure, created only as the corresponding functionality is
implemented:

```text
ds/
  graph/
    directed.go      # generic adjacency storage with stable insertion order
    weighted.go      # reusable weighted directed graph
    graph_test.go
  heap/              # existing priority queue
  set/               # existing sets
algo/
  graphs/
    topsort/         # existing Kahn algorithm and compatibility API
    cycle/           # reusable cycle discovery when needed
    traversal/       # graph reachability when needed
  scheduling/
    dag/             # generic unit-cost list scheduling; critical path later
compute/
  graph/
    builder.go       # mutable construction, graph-local node handles
    command.go       # access declarations and stream submission contract
    graph.go         # immutable snapshot of nodes and dependencies
    compile.go       # validation and device-bound schedule
    executable.go    # reusable bound executable, private stream management
    run.go           # per-run progress, completion and failures
    graph_test.go
  view/
    region.go        # type-erased conservative storage footprints
  plan/              # keep existing single-stream replay API
```

Generic graph containers must not import compute or execute callbacks.
Algorithms consume small read-only graph interfaces rather than depending on
a particular concrete graph representation. Keep generic graph algorithms
out of ds; keep computation-specific commands, memory hazards, execution,
device placement and native graph lowering out of ds and algo/graphs.
Generic list scheduling may accept nodes, precedence edges, estimated
durations and abstract workers; it must not know compute.Device.

The existing topsort.Graph and WeightedGraph types combine storage and
methods such as TopologicalSort and HasCycle. Extract structural storage
into ds/graph, including clone, merge, adjacency queries and optionally
weighted edges, preserving insertion order, zero-value behavior and
snapshot semantics. Keep legacy topsort constructors/types as thin
compatibility wrappers delegating to ds/graph and topo/cycle algorithms.
The dependency direction must remain algo -> ds, never the reverse.
Existing error identities and ordering behavior are compatibility tests.
The read-only topsort.DirectedGraph interface already accepts any suitable
container. Do not invent a separate adjacency structure in compute.

## Graph model

A node is one host submission command, typically wrapping one asynchronous
numerical operation. An operation may internally launch several native
kernels, for example a norm reduction; its node completes only once all
work submitted by that command is complete. Native PTX entry points are
not graph node identities.

A directed edge u -> v means completion of u must precede execution of v.
It can originate from an explicit ordering dependency or a detected
conflicting access. Duplicate edges are coalesced. Independent nodes are
eligible for parallel scheduling.

A Builder is single-owner, mutable and append-only in v1. Add returns a
graph-local NodeID; zero and foreign IDs are rejected. Explicit dependencies
must refer to earlier nodes, making normal construction acyclic by design.
IDs should include builder ownership (e.g. opaque owner + index), not just an
integer reused across builders. Build returns a detached immutable snapshot
and does not transfer the ownership of external buffers. Commands and access
lists are copied, and opaque closure captures must remain immutable except
for intentionally bound live data. Validate topology again at compile
boundaries with the existing Kahn algorithm.

Graph is a logical DAG with concrete view bindings in v1; it is not bound
to a CUDA handle. Reusable graph topology with symbolic inputs, descriptor
inference and per-invocation bindings is a later enhancement, not needed
to schedule existing in-place numerical APIs.

## Resource accesses and automatic dependencies

Existing ops mutate buffers and borrowed Go slices. A value-only DAG is not
sufficient: it can miss write-after-read and write-after-write hazards.

For each command, record its complete memory footprint with access mode:

| Operation | Accesses |
| --- | --- |
| Fill(x) | write x |
| Copy(dst, src) | write dst; read src |
| Scale(x, alpha) | read/write x |
| AXPY(y, x, alpha) | read/write y; read x |
| Dot(x, y, result) | read x, y; write result |
| GEMM(C, A, B, alpha, beta) | read A, B; conservatively read/write C |
| SpMV(y, A, x) | read values, index arrays, x; read/write y as required |
| Triangular solve | read coefficients; read/write RHS |

For overlapping storage, preserve insertion order if either access writes:

- RAW: earlier write before later read.
- WAR: earlier read before later write.
- WAW: earlier write before later write.
- RAR: no dependency required.

Use actual storage identity and byte footprints, not graph IDs, logical shapes,
different view instances or descriptor equality. Extend view with an opaque
Region that retains its backing view/storage and exposes conservative overlap
and device/liveness validation. For native buffers the identity is the exact
compute.Buffer plus byte range; for host memory compare live backing byte
ranges via the existing view alias machinery, including independently sliced
and differently typed views. Preserve owners, do not persist bare uintptr
addresses as long-lived identity keys. Treat strided overlap conservatively,
allow negative and zero strides, and ignore genuinely empty footprints.

Sparse operands need one footprint per involved allocation (values, offsets,
indices), not a logical matrix bounding rectangle. Explicit transfer and host
operations require separate contracts and are excluded from v1 unless their
source/destination footprints and asynchronous lifetime are fully represented.
Host-only helpers are not silently treated as stream-safe.

Initial dependency inference: compare each submitted command against earlier
commands' declared regions and add direct hazard edges. O(N^2 * A^2) worst
case for N commands and up to A accesses each, practical as a reference
implementation and easy to verify. Same-mode duplicate regions may be
coalesced; never create a self-edge within a command. Later use allocation-
indexed last-writer/reader tracking and interval queries with equivalent
ordering, reducing redundant edges. A conservative overlap is safe but may
reduce parallelism. Operation-specific alias legality is still enforced by
ops; graph hazard inference does not legalize an invalid in-place kernel.

Custom commands are trusted: they must declare every external access,
explicitly declare non-memory ordering requirements, and not touch undeclared
storage or mutate hidden shared host state. Reject unknown-access commands
in graph-parallel mode; do not pretend arbitrary callbacks are analyzable.
A nil access list means unknown and is rejected; a non-nil empty list
explicitly declares no memory access. Ordered side effects need explicit edges. External host or other-stream accesses are
still the caller's responsibility.

## Implemented API (abridged)

```go
type NodeID struct { /* opaque builder identity and index */ }

type AccessMode uint8
const (
    Read AccessMode = iota + 1
    Write
    ReadWrite
)

type Access struct {
    Region view.Region
    Mode   AccessMode
}

type SubmitFunc func(context.Context, *compute.Stream) error

type Command struct {
    Name     string
    Accesses []Access
    // Optional side-effect-free preflight; never submit or read live results.
    Validate func(context.Context, *compute.Execution) error
    Submit   SubmitFunc
}

type Builder struct { /* mutable graph and commands */ }
func NewBuilder() *Builder
func (b *Builder) Add(cmd Command, after ...NodeID) (NodeID, error)
func (b *Builder) Build() (*Graph, error)

type Graph struct { /* immutable snapshot */ }

type CompileOptions struct {
    MaxStreams int // 0 defaults to 1; positive explicitly opts into lanes
}
func Compile(ctx context.Context, e *compute.Execution,
    g *Graph, opts CompileOptions) (*Executable, error)

type Executable struct { /* bound execution, immutable schedule */ }
func (e *Executable) Submit(ctx context.Context) (*Run, error)
func (e *Executable) Run(ctx context.Context) error
func (e *Executable) Close() error

type Run struct { /* per-run queues, events, completion and error result */ }
func (r *Run) Ready() (bool, error)
func (r *Run) Wait(ctx context.Context) error
func (r *Run) Close() error
```

A Submit callback calls existing asynchronous operation methods; it does not
run inside an already-admitted kernel callback, wait synchronously for its own
stream, create extra streams, or record dependencies on its own. Kernel
identity and dispatch remain in the existing typed ops layer. Start with
explicit command builders; add typed graph adapters for common kernels next.
Avoid a universal untyped dispatch registry based on strings. Command.Name
is for diagnostics only. A typed prepared operation can also be wrapped in
a command, and lends itself to later pre-resolution support.

Illustrative use (error checks abbreviated):

```go
b := graph.NewBuilder()
ops := vector.Float64()

// x and y may be disjoint or overlapping; accesses determine ordering.
a, err := b.Add(graph.Command{
    Name: "scale-x",
    Accesses: []graph.Access{{Region: x.Region(), Mode: graph.ReadWrite}},
    Submit: func(ctx context.Context, s *compute.Stream) error {
        return ops.ScaleAsync(ctx, s, x, 2)
    },
})
// check err
c, err := b.Add(graph.Command{
    Name: "scale-y",
    Accesses: []graph.Access{{Region: y.Region(), Mode: graph.ReadWrite}},
    Submit: func(ctx context.Context, s *compute.Stream) error {
        return ops.ScaleAsync(ctx, s, y, 3)
    },
})
// check err
_, err = b.Add(graph.Command{
    Name: "dot",
    Accesses: []graph.Access{
        {Region: x.Region(), Mode: graph.Read},
        {Region: y.Region(), Mode: graph.Read},
        {Region: result.Region(), Mode: graph.Write},
    },
    Submit: func(ctx context.Context, s *compute.Stream) error {
        return ops.DotAsync(ctx, s, x, y, result)
    },
}, a, c) // optional explicit dependencies; hazards already infer these
// check err
g, err := b.Build()
// check err
execGraph, err := graph.Compile(ctx, execution, g,
    graph.CompileOptions{MaxStreams: 2})
// check err
defer execGraph.Close()
run, err := execGraph.Submit(ctx)
if run != nil {
    defer run.Close()
}
if err != nil {
    // The deferred Close drains any partially accepted run.
    return err
}
if err := run.Wait(ctx); err != nil {
    return err
}
// Now read or explicitly transfer the result.
```

For numerical code, prefer typed adapters that derive Accesses from typed
views automatically so application code does not repeatedly describe the same
kernel signature. Keep callbacks available for trusted extensions.

## Compile and execution

Compile validates all declared regions against the same exact opened device,
the execution options, node IDs, topology, and optional per-command
preflight. The existing ops still validate shapes, residency, alias legality
and dispatch at submission. Some kernels cannot be fully pre-resolved with
the initial callback API; Compile is not a promise that all future
submissions will succeed. Closing buffers or changing external data between
compile and submission remains observable. Revalidate liveness at replay.

Build a stable topological order using the existing Kahn algorithm. In v1,
the schedule is a deterministic static lane assignment with one lane by
default. More lanes are explicit and bounded by MaxStreams. The generic list scheduler in algo/scheduling/dag estimates unit-duration
nodes and selects the earliest estimated finish lane, preferring a
predecessor lane on ties. It is deterministic, not necessarily optimal.
A subsequent algorithm can prioritize the critical path and use measured
cost estimates. CPU
lanes compete with existing multicore kernels; native lanes compete for
hardware resources.

For each node following the topological order:

1. All predecessor nodes have been admitted and any needed producer event
   has been recorded. On a cross-lane edge, call consumer.WaitEvent with
   the recorded producer event. No host wait is needed for ordinary edges.
2. Submit the command on its assigned lane. Same-lane edges need no events
   because the lane is FIFO.
3. Record an event once after a successful producer needed by any
   cross-lane successors. Share it for fan-out; keep it alive until all
   waits have been admitted or until run cleanup.
4. Record terminal completion for each used lane. The Run observes and
   aggregates all lane results; a joined completion marker on a single lane
   is insufficient as the only source of deferred error reporting.

All lanes belong to the same exact opened device; existing WaitEvent
rejects cross-device events. Topological admission plus recorded producers
avoids creating waits on unrecorded events, including bounded software
queues. The host may block on queue capacity; asynchronous completion is
not the same as nonblocking admission.

A Run owns exclusive private streams/events for v1; no externally shared
queue can interleave arbitrary submissions. Allocate streams before
admission. Close/drain them at completion or failure, with error-aware
cleanup that cannot be interrupted by a canceled admission context.
Pooling lanes after successful cleanup is an optimization, not a v1
requirement. Report stream creation overhead in benchmarks. Reuse only
clean queues since deferred errors may be sticky.

The executable is logically reusable but its actual views are bound; allow
only one active run per executable initially. Distinct executables with
aliasing external storage and arbitrary outside operations require caller
synchronization. Immutable logical graph inspection is concurrency-safe;
a builder is not concurrency-safe. Run Ready, Wait and Close should have
documented concurrent semantics consistent with stream.Event.

An empty graph is a valid no-op. No dispatch fallback, device transfer,
kernel fusion, allocation, or host synchronization is performed implicitly
just to make an unsupported kernel work. Device options including
Deterministic are preserved; stable scheduling alone does not make
nondeterministic kernels deterministic.

## Partial submissions, failures and lifetime

- Admission context cancellation stops further admission; it does not
  cancel accepted work. If submission fails at node K, report the node
  ID/name and stop admitting subsequent nodes; no rollback.
- Once work may have been accepted (a callback may admit several kernels
  before returning an error), Submit returns a non-nil Run even alongside
  an error. It owns drainage/cleanup, including a failed terminal-record
  path; caller must wait/close it. Before any accepted work, Submit can
  return nil and error after cleanup.
- Run.Wait(ctx) observes completion and aggregated errors or cancellation
  of the wait. Run.Close drains and releases run-owned streams and events,
  idempotently; closure must not be used as cancellation. Synchronous
  Executable.Run must always handle the partial-run result and drain it
  before returning, even if its context was canceled.
- Deferred failures may be visible only at events or stream drain. Native
  device-side status failures are not necessarily propagated as cancellation
  through a WaitEvent dependency; CPU software streams currently propagate
  the event result. Already admitted dependent kernels may execute on GPU.
  No promise of failure-atomic output or fail-stop descendants. Numerical
  phases requiring error-gated control flow must use explicit successful
  host completion before admitting the next phase.
- Borrowed external buffers and host slices remain valid, and conflicting
  access is prohibited until successful completion or safe drain. A device
  driver failure is not proof of completion; runtime/backend lifetime
  handling remains authoritative in that case. No early reclamation of
  graph-owned memory on cancellation or uncertain failure.
- Executable.Close drains its active Run and prevents further submissions.
  Runtime/device closure follows existing ownership and error rules.

## Future optimizations, not prerequisites

1. **Typed operation adapters** generate reliable accesses, validation and
   prepared submissions for the six implemented kernel families.
2. **Symbolic inputs and outputs** separate logical value identity from
   storage binding. A generic SSA-like dataflow IR can express temporaries
   and ordered mutation (versioned values), enabling safe pruning and
   allocation planning. V1 callbacks are opaque, so no dead-code elimination,
   algebraic rewriting or fusion is allowed yet.
3. **Workspace reuse** considers DAG happens-before, not just intervals
   in an arbitrary topological order: storage can be reused only after all
   consumers are complete or after explicit ordering is added. Reusing the
   existing memory allocator is preferable to a separate pool.
4. **Cost-aware scheduling** uses generic DAG critical path and list
   scheduling in algo/scheduling. Benchmarks supply realistic costs.
5. **Native graph lowering** is optional: lower compatible closed
   subgraphs into backend executables, preserving access semantics and
   dependencies. Current CUDA VectorGraph supports only fixed AXPY/Scale
   sequences; it is not sufficient to lower an arbitrary DAG. A native
   backend compiler and capture-safe structured operation representation
   are required. No dependency from generic graph to CUDA and no capture
   of arbitrary callbacks. CPU/software graph replay remains valid.
6. **Multi-device placement** requires explicit data residence, transfers,
   cross-device completion coordination and budgets. Existing device-local
   events cannot synchronize different opened devices directly. No hidden
   CPU fallback.

## Implementation and verification plan

Phases 1–5 are implemented, including a real CUDA integration test.
Phase 6 is the next optimization and benchmarking task.

1. Extract generic directed/weighted storage into ds/graph and preserve
   existing topsort APIs. Unit tests cover zero value, snapshots, duplicate
   edges, deletion, weights, cycles, deterministic order and compatibility.
2. Implement region/access semantics, builder, immutable graph,
   hazard inference and cycle/ownership validation. Test RAW/WAR/WAW/RAR,
   host overlapping subslices, disjoint ranges, stride edge cases, sparse
   component footprints, empty buffers, foreign node IDs and snapshots.
3. Compile a single-device schedule and single-lane executor using the
   current stream/event abstractions. Test single-lane equivalence to eager
   execution, empty graphs, validation and cancellation/partial submission.
4. Add multiple lanes and cross-stream event dependencies. Test fork/join,
   actual CPU concurrency using controlled latches (not timing thresholds),
   chained hazards, cross-lane fan-out, errors and cleanup, replay,
   determinism options, race detector and closed-device behavior.
5. Test real CUDA on native buffers and resident scalar results, checking
   numerical agreement with CPU and reporting unsupported operations; add
   a test for deferred error observation without promising cancellation.
6. Benchmark direct eager calls, prepared operations / compute.plan,
   one-lane graph and multi-lane graph separately. Report construction,
   compile, submit latency and end-to-end synchronized runtime; distinguish
   small dispatch-bound kernels from large compute/bandwidth-bound kernels.
   Native CUDA graph capture/replay is a separate benchmark once supported.

The first useful release is the graph data structure extraction plus a
single-device, dependency-correct host scheduler. Symbolic values, fusion
and native graph compilation can be introduced incrementally without
changing existing algorithms or breaking the typed operation APIs.
