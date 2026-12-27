# Request/response middleware

`go-toolkit/patterns/middleware` implements keyed, bidirectional
request/response pipelines on top of
[`patterns/cor`](../cor/README.md). It is designed for transport
middleware, encoding/decoding, authentication, logging, metrics,
validation, and message transformations.

An element has a unique key and two phase-specific callbacks. Both
phases share a single dependency graph and cached execution plan;
registration cannot succeed for only one phase.

## Execution order

Assume three elements with forward order A, B, C:

```text
Server:  request  -> A -> B -> C
         response -> C -> B -> A

Client:  request  -> C -> B -> A
         response -> A -> B -> C
```

| Role | Request order | Response order |
| --- | --- | --- |
| Server (`New(true)`) | Forward | Reverse |
| Client (`New(false)`) | Reverse | Forward |

Forward means the canonical topological order of the dependency graph,
not necessarily insertion order. Relative insertion constraints always
describe that forward order regardless of role.

A zero-value `Middleware[P, K]` is a server pipeline.

## Quick start

```go
package main

import (
	"fmt"
	"go-toolkit/patterns/cor"
	"go-toolkit/patterns/middleware"
)

func main() {
	m := middleware.New[*[]string, string](true)

	element := func(id string) middleware.FuncElement[*[]string, string] {
		return middleware.FuncElement[*[]string, string]{
			ID: id,
			Request: func(next cor.NextFn, events *[]string) error {
				*events = append(*events, "request:"+id)
				return next()
			},
			Response: func(next cor.NextFn, events *[]string) error {
				*events = append(*events, "response:"+id)
				return next()
			},
		}
	}

	if err := m.Add(element("logging"), element("validation")); err != nil {
		panic(err)
	}
	var events []string
	if err := m.PassThroughRequestChain(&events); err != nil {
		panic(err)
	}
	if err := m.PassThroughResponseChain(&events); err != nil {
		panic(err)
	}
	fmt.Println(events)
	// [request:logging request:validation response:validation response:logging]
}
```

An element can implement `ElementInterface[P, K]` directly. For a
function-based element use `FuncElement[P, K]`. A nil `Request` or
`Response` function transparently calls `next()`; use this for
request-only or response-only middleware.

The payload type `P` may be a value, pointer or interface. For mutable
payloads, use a pointer. The key type `K` must be comparable and
equal to itself, as required by the underlying CoR chain. The existing
`middleware.Key{Name: ...}` is available for named keys; if using
`*Key`, two pointers are different keys even when their names match.

## Continuations and phase boundaries

Each callback receives the payload and a `cor.NextFn` continuation.
A handler can act before and after the continuation, return an error,
or omit the continuation to short-circuit its current phase. A repeated
call runs the remaining handlers again. Invoke it synchronously within
the handler.

```go
Request: func(next cor.NextFn, p *Payload) error {
	start := time.Now()
	err := next()
	p.Elapsed = time.Since(start)
	return err
},
```

Request and response execution are **independent calls**. Executing a
request phase does not automatically invoke a transport, business
handler, or response phase. The caller decides when and whether to run
the response phase and which payload to provide. Errors and panics are
not intercepted by middleware; handlers can wrap or handle errors
themselves.

## Dependencies and composition

```go
// Given elements auth and logging:
if err := m.InsertBefore("logging", auth); err != nil {
	return err
}
if err := m.Add(logging); err != nil {
	return err
}
if err := m.Validate(); err != nil {
	return err
}
```

Before/after constraints express precedence, not immediate adjacency.
An element may reference a not-yet-registered target, allowing independent
modules to describe ordering. Unresolved references do not count toward
`Length()`. Until resolved, both phase methods, the key inspection
methods, and `Validate` return `cor.ErrMissingHandler` without executing
any callbacks.

Cyclic dependencies, invalid keys, and duplicate registration attempts
are rejected atomically. `Add(a, b, c)` either registers all three
elements or none. Nil and typed-nil elements are rejected rather than
silently skipped. The element's `Key()` method is evaluated once per
registration, outside chain locks.

Use `combined, err := base.Join(extra, another)` to combine independent
pipelines. Join merges ordering constraints and registered elements,
resolves cross-pipeline references when possible, and rejects duplicate
registered keys or cycles. Nil arguments are skipped. The inputs are not
changed; the receiver's role governs the joined pipeline, even when other
inputs have a different role. Joins capture each input separately.

`Clone()` returns an independent copy of the pipeline structure and role.
Clone and Join share the underlying elements and their captured state,
not deep copies of application handlers.

## Public API

| Method | Purpose |
| --- | --- |
| `New[P, K](isServer)` | Constructs a concrete `*Middleware[P, K]`. |
| `IsServer()` | Reports the configured role. |
| `Add(elements...)` | Atomically registers a batch for both phases. |
| `InsertBefore(target, element)` | Adds a forward precedence constraint. |
| `InsertAfter(target, element)` | Adds a forward succession constraint. |
| `Length()` | Number of registered elements. |
| `Validate()` | Validates ordering without invoking callbacks. |
| `RequestKeys()` | Detached snapshot in request execution order. |
| `ResponseKeys()` | Detached snapshot in response execution order. |
| `PassThroughRequestChain(payload)` | Invokes request handlers only. |
| `PassThroughResponseChain(payload)` | Invokes response handlers only. |
| `Clone()` | Copies pipeline structure. |
| `Join(others...)` | Composes pipelines, returning a new pipeline and error. |

Registration and composition errors match both the compatibility
sentinel `middleware.ErrChainBuildingFailed` and the underlying
`cor` sentinel through `errors.Is`:

| Underlying error | Reason |
| --- | --- |
| `cor.ErrDuplicateKey` | Duplicate registered key. |
| `cor.ErrCycleDetected` | Cyclic precedence constraints. |
| `cor.ErrNilHandler` | Nil or typed-nil element. |
| `cor.ErrInvalidKey` | Uncomparable dynamic key or non-reflexive key. |
| `cor.ErrMissingHandler` | Unresolved reference during validation, key inspection or execution. |

Validation/inspection errors are returned directly from CoR. Callback
errors are returned as provided by the handlers, not wrapped in a
configuration error.

## Concurrency and performance

The pipeline delegates synchronization, validation, and caching to one
CoR chain. A phase invocation selects the appropriate callbacks and
traversal direction; reverse traversal uses the same immutable plan via
`cor.Chain.PassThroughReverse`. No second graph, copied reverse plan or
lock around application callbacks is needed.

- All pipeline methods are safe for concurrent calls; do not copy the
  middleware value after first use.
- Each phase captures the current plan. Changes during a running phase
  affect only subsequent invocations, including a later response phase.
  A request/response pair is not an atomic snapshot across both calls.
- User-provided elements and payloads must protect their shared state.
- A cold execution validates and materializes the plan. Subsequent
  executions visit only handlers reached by the continuations.
- `Length` is O(1); inspecting keys takes O(n) to return a detached
  slice. Batch registration, validation, cloning and joining inherit
  the CoR chain's complexity.

## Migration from the extracted mesh-master package

- Use `go-toolkit/patterns/middleware` and `go-toolkit/patterns/cor`.
- `New(true/false)` retains the role semantics but returns
  `*Middleware[P, K]`, not `Interface[P, K]`. Consumers can define a
  narrow interface where needed.
- `ElementInterface`, `Key`, the phase method names and `cor.NextFn`
  remain available. The old empty `Options`, constructor interface and
  empty `ObjectInterface` marker were removed; use `any` for the
  marker. The constructor had no working middleware options to preserve.
- `Add` now accepts a variadic batch; existing ordinary single-element
  calls work unchanged, but interfaces declaring a non-variadic
  `Add` method must be updated.
- `Join` now returns `(*Middleware[P, K], error)`; check its result.
- Both phases can no longer diverge after failed registration.
- Underlying construction errors are preserved instead of being
  collapsed into a single sentinel.

## Verification

From the repository root:

```sh
go test ./patterns/middleware -cover
go test -race ./patterns/...
go vet ./patterns/...
go test ./patterns/middleware -run='^$' -bench=. -benchmem
```
