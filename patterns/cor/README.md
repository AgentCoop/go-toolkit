# Chain of responsibility

`go-toolkit/patterns/cor` provides a generic, concurrent-safe, keyed
chain of responsibility. It is suitable for request/response middleware,
validation, packet filters, authorization and extensible processing pipelines.

Each handler receives the same request and a continuation (`NextFn`).
It decides whether and when to invoke the remainder of the chain.

## Quick start

```go
package main

import (
	"fmt"
	"strings"

	"go-toolkit/patterns/cor"
)

func main() {
	type Request struct{ Text string }

	c := cor.New[*Request, string]()
	err := c.Append(
		cor.FuncHandler[*Request, string]{
			ID: "trim",
			Handle: func(next cor.NextFn, r *Request) error {
				r.Text = strings.TrimSpace(r.Text)
				return next()
			},
		},
		cor.FuncHandler[*Request, string]{
			ID: "uppercase",
			Handle: func(next cor.NextFn, r *Request) error {
				r.Text = strings.ToUpper(r.Text)
				return next()
			},
		},
	)
	if err != nil {
		panic(err)
	}

	r := &Request{Text: "  hello  "}
	if err := c.PassThrough(r); err != nil {
		panic(err)
	}
	fmt.Println(r.Text) // HELLO
}
```

Implement `ElementHandler[R, K]` directly for stateful handlers, or use
`FuncHandler[R, K]` for simple functions. Request type `R` can be a
value, pointer, or interface; key type `K` must be comparable and
reflexive (`key == key`). Zero and nil interface keys are allowed.
Handlers that mutate a request should normally accept a pointer.

## Execution

```text
             next()             next()
handler A  ----------> handler B ----------> handler C ----> nil
          <----------           <----------
              error                 error
```

- A handler can perform work before or after calling `next()`, making
  the chain suitable for middleware with paired setup/cleanup.
- Not calling `next()` short-circuits the remaining handlers.
- Returning an error propagates it to the caller of that handler; the
  previous handler may inspect, wrap, handle or return it.
- Repeating `next()` deliberately executes the remainder again (e.g. a
  retry over the same request). Call it synchronously within the handler,
  not from an asynchronously retained continuation.
- An empty chain returns nil. Panics are not recovered by the chain.
- No application callback runs if the ordering cannot be resolved.

## Ordering and forward references

Handlers are registered by unique keys. `Append` registers one or more
handlers. `InsertBefore(target, handler)` and
`InsertAfter(target, handler)` add *ordering constraints*, not immediate
adjacency requirements. Internally, edges point from prerequisite to
dependent, and the chain delegates to `ds/graph` and
`algo/graphs/topsort` for deterministic topological ordering.

The underlying topological sort uses FIFO Kahn ordering: initially
available keys are queued in graph insertion order, and newly available
keys are added to the queue in that order. A forward reference introduces
a graph node at its first mention. With no constraints or placeholders,
execution order is simply append order.

A target need not be registered yet. This allows independently configured
modules to describe relative ordering before all participants are known:

```go
// Given handlers "auth" and "logging" of the same request/key types:
if err := c.InsertBefore("logging", auth); err != nil {
	return err
}
if err := c.Append(logging); err != nil {
	return err
}
if err := c.Validate(); err != nil {
	return err
}
```

An unresolved target is not a handler and does not increase `Length()`.
Until it is registered, `Validate`, `Keys`, `PassThrough` and `PassThroughReverse` return
`ErrMissingHandler`. Cyclic constraints (including self-reference) are
rejected at insertion or join time, without changing the existing chain.

`cor.New[R, K](cor.Options{}.WithReverseOrder())` executes the complete
forward topological order in reverse. This is useful for response middleware
that must reverse request-side ordering. Before/after constraints always
describe **forward** order.

`PassThroughReverse(request)` executes the opposite of the configured
order using the same immutable plan, without altering the chain or
copying the plan. This supports bidirectional consumers such as
[`patterns/middleware`](../middleware/README.md).

## API

| API | Description |
| --- | --- |
| `New[R, K](opts...)` | Returns a configured `*Chain[R, K]`; its zero value also works. |
| `Append(handlers...)` | Registers a batch atomically; skips nil and typed-nil handlers. |
| `InsertBefore(target, handler)` | Registers a handler and a forward before constraint. |
| `InsertAfter(target, handler)` | Registers a handler and a forward after constraint. |
| `Length()` | Number of registered handlers (not placeholders). |
| `Validate()` | Checks execution readiness without invoking handlers. |
| `Keys()` | Returns a detached list of keys in execution order. |
| `PassThrough(request)` | Executes a snapshot of the chain. |
| `PassThroughReverse(request)` | Executes the same plan in the opposite order. |
| `Clone()` | Returns an independently mutable structural copy. |
| `Join(chains...)` | Returns a new chain and error; merges ordering constraints. |

Use `errors.Is` for errors:

| Sentinel | Meaning |
| --- | --- |
| `ErrDuplicateKey` | A handler with the same key is already registered. |
| `ErrMissingHandler` | A referenced handler is not registered. |
| `ErrCycleDetected` | The ordering constraints form a cycle. |
| `ErrNilHandler` | An insertion received nil, or a function adapter has a nil callback. |
| `ErrInvalidKey` | The key contains an uncomparable dynamic value or is not equal to itself (e.g. NaN). |

The first three sentinels retain the corresponding `topsort` error
identities. Callback errors are returned unchanged unless a handler
explicitly transforms them.

## Composition

`combined, err := base.Join(extra, another)` merges the graphs and
registered handlers into an independent chain. It preserves graph insertion
order and all explicit constraints, skipping nil input chains. Any
duplicate registered key or cycle introduced by combining the graphs is an
error, even when both input chains are valid individually. A placeholder
may be resolved by a handler in another input or by later registration;
call `Validate` when configuration is complete.

The base chain's reverse-order option determines execution order of the
result, not the options of individual inputs. `Clone` and `Join` copy
structure, not handler state: callbacks (including closures and pointer
receivers) are shared with their original chains.

## Concurrency and cost

Chain operations are synchronized using a read/write mutex. The resolved
execution plan (or validation error) is cached until successful mutation.
Executions capture the immutable plan and release locks before invoking
callbacks; a concurrent registration affects future executions, not a
request already in progress. Handler key extraction also occurs outside
chain locks. Handlers are responsible for synchronizing shared state and
for not concurrently mutating the same request unless explicitly safe.

Clone observes one consistent structural snapshot. Join reads a consistent
snapshot of each chain separately, rather than a simultaneous transaction
across all chains.

- Length: O(1).
- Append: O(batch size) expected, ignoring user callback/key cost.
- Insert: stages a graph copy and checks cycles via topological sorting.
- First validation/execution after mutation: topological sort plus O(n)
  plan materialization; subsequent reads reuse the cached plan.
- PassThrough: proportional to handlers actually visited; continuations
  are constructed lazily, so short-circuiting avoids the remaining work.
- Keys: O(n) to return a detached snapshot.

## Migration from the extracted mesh-master package

- Uses `go-toolkit/lang/funcopt.Option[cor.Options]` rather than the old
  untyped functional-option API.
- Constructors return `*cor.Chain[R, K]` instead of `cor.Interface[R, K]`.
  Define a narrow interface in the consuming package if abstraction is
  needed. The `ElementHandler` and `NextFn` contracts are unchanged.
- `Join` now returns `(*Chain[R, K], error)`; check the error instead of
  accepting a partially merged chain.
- Failed registration is atomic. Self-cycles and indirect cycles are
  rejected immediately. Forward references can now be fulfilled instead
  of reserving unusable keys or causing panics.
- `Length` counts handlers, not graph nodes. Nil append arguments still
  are ignored; nil relative insertions now return an error.

## Verification

From the repository root:

```sh
go test ./patterns/cor -cover
go test -race ./patterns/cor
go vet ./patterns/cor
go test ./patterns/cor -run='^$' -bench=. -benchmem
```
