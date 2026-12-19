# Computation graphs

The graph engine schedules an immutable dependency graph of existing
asynchronous numerical operations. It works on one exact opened device,
including CPU and CUDA. The runtime still owns kernel dispatch, native
memory and stream/event handling.

- **Builder** constructs commands, explicit edges and automatically
  inferred memory-hazard edges.
- **Graph** is an immutable, inspectable snapshot.
- **Executable** holds a reusable schedule bound to one execution.
- **Run** owns one submission's private stream lanes, events and final
  drainage result.

Generic containers are in [ds/graph](../../ds/graph), topological sorting
in [algo/graphs/topsort](../../algo/graphs/topsort), and generic list
scheduling in [algo/scheduling/dag](../../algo/scheduling/dag).

## Example

The following example assumes an execution and three compatible live
float64 vector views, with a one-element result:

```go
func computeDot(ctx context.Context, e *compute.Execution,
    x, y, result view.Vector[float64]) error {
    ops := vector.Float64()
    b := graph.NewBuilder()

    _, err := b.Add(graph.Command{
        Name: "scale-x",
        Accesses: []graph.Access{
            {Region: x.Region(), Mode: graph.ReadWrite},
        },
        Submit: func(ctx context.Context, s *compute.Stream) error {
            return ops.ScaleAsync(ctx, s, x, 2)
        },
    })
    if err != nil { return err }

    _, err = b.Add(graph.Command{
        Name: "scale-y",
        Accesses: []graph.Access{
            {Region: y.Region(), Mode: graph.ReadWrite},
        },
        Submit: func(ctx context.Context, s *compute.Stream) error {
            return ops.ScaleAsync(ctx, s, y, 3)
        },
    })
    if err != nil { return err }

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
    })
    if err != nil { return err }

    g, err := b.Build()
    if err != nil { return err }
    ex, err := graph.Compile(ctx, e, g,
        graph.CompileOptions{MaxStreams: 2})
    if err != nil { return err }
    defer ex.Close()
    return ex.Run(ctx)
}
```

The two scale operations are eligible for independent lanes when their
footprints do not overlap. The dot node waits for both. With overlapping
views, graph construction automatically preserves their insertion order.
The underlying numerical operations still enforce their own alias and
shape rules. The result remains resident on the selected device; transfer
it explicitly if needed.

For asynchronous usage:

```go
run, err := ex.Submit(ctx)
// A non-nil run can accompany an admission error.
if run != nil {
    defer run.Close()
}
if err != nil {
    return err
}
return run.Wait(ctx)
```

Wait cancellation does not cancel accepted computation. Run.Close drains
the run even after cancellation. A synchronous ex.Run always drains before
returning. Independent runs on the same bound executable are prohibited
until the previous one completes; separate executables accessing overlapping
memory must be coordinated by the caller.

## Access and scheduling contracts

- Commands must declare every external memory region they touch, and use only
  the supplied stream. A nil access list is rejected; a non-nil empty list
  declares no memory access. Explicit predecessor IDs can express ordering
  constraints not established through memory.
- Dense regions use conservative physical byte intervals, even for
  negative strides, broadcast and overlapping host subslices.
  Sparse COO/CSR/CSC views and host/device CSR objects expose region lists
  for numerical values and structural arrays. Structural arrays remain
  read-only. Independent overlapping reads do not introduce edges;
  overlapping accesses where either writes do.
- Graph snapshots detach access lists and adjacency; callbacks are trusted
  and their captured bindings must remain stable.
- Compilation and replay check region/device liveness and optional command
  validation. Operation-specific validation and dispatch still occur when
  the existing operation is submitted.
- MaxStreams defaults to one. The unit-cost list scheduler opts into
  multiple streams only when requested. It is not a GPU performance model.
- Cross-lane dependencies use events. Same-lane dependencies are ordered
  by the stream. All lanes are drained, including on partial submission
  failure. Deferred accelerator errors do not guarantee that dependents
  were canceled; test completion before using outputs.
- Keep borrowed memory live and do not access conflicting data externally
  until successful completion or safe drain. Device-driver failures may
  require backend/runtime-specific reclamation.

This is the host-scheduled first release. It does not interpret opaque
callbacks, fuse kernels, perform automatic transfers, implement symbolic
values, or capture an arbitrary graph as one native CUDA Graph. See
[the architecture document](../docs/dynamic-computation-graphs.md) for
future steps.
