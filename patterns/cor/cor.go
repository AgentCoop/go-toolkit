// Package cor implements a keyed chain of responsibility with dependency-based
// ordering and middleware-style continuations.
package cor

import (
	"errors"
	"fmt"
	"reflect"
	"slices"
	"sync"

	"go-toolkit/algo/graphs/topsort"
	"go-toolkit/ds/graph"
)

// Errors returned by chain operations. The graph errors retain their identity
// so callers may use errors.Is with either package's sentinel.
var (
	ErrDuplicateKey   = topsort.ErrDuplicateNode
	ErrMissingHandler = topsort.ErrNodeNotFound
	ErrCycleDetected  = topsort.ErrCycleDetected
	ErrNilHandler     = errors.New("cor: nil handler or callback")
	ErrInvalidKey     = errors.New("cor: key must be comparable and equal to itself")
)

type entry[R any, K comparable] struct {
	key      K
	callback func(NextFn, R) error
}

// Chain stores keyed handlers and their ordering constraints. Its zero value is
// ready for use. All methods are safe for concurrent use; do not copy a Chain
// after first use. Execution captures an immutable plan, so modifications by
// handlers or other goroutines affect subsequent executions only.
type Chain[R any, K comparable] struct {
	mu       sync.RWMutex
	graph    graph.Graph[K]
	handlers map[K]entry[R, K]
	opts     Options

	// plan and its error are immutable once published. Invalidating the
	// cache replaces the slice, never modifying a plan in use.
	plan      []entry[R, K]
	planErr   error
	planValid bool
}

func validKey[K comparable](key K) bool {
	// Interface-valued keys can contain non-comparable values. NaN-containing
	// keys are comparable but cannot be found in a map after insertion.
	return reflect.ValueOf(&key).Elem().Comparable() && key == key
}

func isNil(v any) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		return rv.IsNil()
	default:
		return false
	}
}

// capture runs user-defined Key outside the chain lock.
func capture[R any, K comparable](handler ElementHandler[R, K]) (entry[R, K], error) {
	if isNil(handler) {
		return entry[R, K]{}, ErrNilHandler
	}
	switch h := handler.(type) {
	case FuncHandler[R, K]:
		if h.Handle == nil {
			return entry[R, K]{}, ErrNilHandler
		}
	case *FuncHandler[R, K]:
		if h.Handle == nil {
			return entry[R, K]{}, ErrNilHandler
		}
	}
	key := handler.Key()
	if !validKey(key) {
		return entry[R, K]{}, fmt.Errorf("%w: %v", ErrInvalidKey, key)
	}
	return entry[R, K]{key: key, callback: handler.Callback}, nil
}

// Length returns the number of registered handlers, excluding unresolved
// forward-reference keys.
func (c *Chain[R, K]) Length() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return len(c.handlers)
}

func (c *Chain[R, K]) invalidate() {
	c.plan, c.planErr, c.planValid = nil, nil, false
}

func (c *Chain[R, K]) register(e entry[R, K]) {
	if c.handlers == nil {
		c.handlers = make(map[K]entry[R, K])
	}
	if !c.graph.HasNode(e.key) {
		_ = c.graph.AddNode(e.key)
	}
	c.handlers[e.key] = e
}

// Append registers handlers in argument order, skipping nil and typed-nil
// handlers. Registration is atomic: on duplicate or invalid keys, nothing is
// added. A handler may fill a previously referenced but unregistered key.
// Ordering constraints take precedence over registration order.
func (c *Chain[R, K]) Append(handlers ...ElementHandler[R, K]) error {
	entries := make([]entry[R, K], 0, len(handlers))
	seen := make(map[K]struct{}, len(handlers))
	for _, h := range handlers {
		if isNil(h) {
			continue
		}
		e, err := capture(h)
		if err != nil {
			return err
		}
		if _, ok := seen[e.key]; ok {
			return fmt.Errorf("%w: %v", ErrDuplicateKey, e.key)
		}
		seen[e.key] = struct{}{}
		entries = append(entries, e)
	}
	if len(entries) == 0 {
		return nil
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	for _, e := range entries {
		if _, ok := c.handlers[e.key]; ok {
			return fmt.Errorf("%w: %v", ErrDuplicateKey, e.key)
		}
	}
	for _, e := range entries {
		c.register(e)
	}
	c.invalidate()
	return nil
}

// InsertAfter registers handler with a constraint that target precedes it in
// forward order (not necessarily immediately). Target may be registered later.
// Invalid/nil handlers, duplicate keys and cycles leave the chain unchanged.
func (c *Chain[R, K]) InsertAfter(target K, handler ElementHandler[R, K]) error {
	return c.insert(target, handler, false)
}

// InsertBefore is like InsertAfter but requires handler to precede target in
// forward order. Target may be registered later.
func (c *Chain[R, K]) InsertBefore(target K, handler ElementHandler[R, K]) error {
	return c.insert(target, handler, true)
}

func (c *Chain[R, K]) insert(target K, handler ElementHandler[R, K], before bool) error {
	e, err := capture(handler)
	if err != nil {
		return err
	}
	if !validKey(target) {
		return fmt.Errorf("%w: %v", ErrInvalidKey, target)
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if _, ok := c.handlers[e.key]; ok {
		return fmt.Errorf("%w: %v", ErrDuplicateKey, e.key)
	}
	// Stage the graph update so even indirect cycles (through unresolved
	// keys) cannot leave behind a partially registered handler or edge.
	g := c.graph.Clone()
	from, to := target, e.key
	if before {
		from, to = e.key, target
	}
	if !g.HasNode(e.key) {
		_ = g.AddNode(e.key)
	}
	if err := g.AddDependency(from, to, graph.AddDependencyOptions{}.WithLoose()); err != nil {
		return err
	}
	if _, err := topsort.TopologicalSort[K](g); err != nil {
		return err
	}

	c.graph = *g
	c.register(e)
	c.invalidate()
	return nil
}

func (c *Chain[R, K]) executionPlan() ([]entry[R, K], error) {
	c.mu.RLock()
	if c.planValid {
		plan, err := c.plan, c.planErr
		c.mu.RUnlock()
		return plan, err
	}
	c.mu.RUnlock()

	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.planValid {
		c.plan, c.planErr = c.buildPlan()
		c.planValid = true
	}
	return c.plan, c.planErr
}

// buildPlan is called under the write lock.
func (c *Chain[R, K]) buildPlan() ([]entry[R, K], error) {
	keys, err := topsort.TopologicalSort[K](&c.graph)
	if err != nil {
		return nil, err
	}
	plan := make([]entry[R, K], 0, len(keys))
	for _, key := range keys {
		e, ok := c.handlers[key]
		if !ok {
			return nil, fmt.Errorf("%w: %v", ErrMissingHandler, key)
		}
		plan = append(plan, e)
	}
	if c.opts.reverseOrder {
		slices.Reverse(plan)
	}
	return plan, nil
}

// Validate checks whether every referenced handler is registered and whether
// the resulting ordering is valid. It does not execute handlers.
func (c *Chain[R, K]) Validate() error {
	_, err := c.executionPlan()
	return err
}

// Keys returns a detached slice of registered keys in execution order.
// It reports unresolved references or invalid ordering without running handlers.
func (c *Chain[R, K]) Keys() ([]K, error) {
	plan, err := c.executionPlan()
	if err != nil {
		return nil, err
	}
	keys := make([]K, len(plan))
	for i, e := range plan {
		keys[i] = e.key
	}
	return keys, nil
}

// PassThrough executes a snapshot of the chain on request. The empty chain
// returns nil. Ordering errors are returned before any callback runs. Callback
// errors and panics are not intercepted. No chain lock is held during callbacks.
func (c *Chain[R, K]) PassThrough(request R) error {
	plan, err := c.executionPlan()
	if err != nil {
		return err
	}
	return execute(plan, request)
}

func execute[R any, K comparable](plan []entry[R, K], request R) error {
	if len(plan) == 0 {
		return nil
	}
	return plan[0].callback(func() error {
		return execute(plan[1:], request)
	}, request)
}

// PassThroughReverse executes the same immutable plan as PassThrough, but in
// the opposite order. It does not change the chain's configured order or copy
// the plan. The same continuation, snapshot and error semantics apply.
func (c *Chain[R, K]) PassThroughReverse(request R) error {
	plan, err := c.executionPlan()
	if err != nil {
		return err
	}
	return executeReverse(plan, request)
}

func executeReverse[R any, K comparable](plan []entry[R, K], request R) error {
	if len(plan) == 0 {
		return nil
	}
	last := len(plan) - 1
	return plan[last].callback(func() error {
		return executeReverse(plan[:last], request)
	}, request)
}

// Clone returns an independently mutable copy of the chain. Registered callbacks
// and their captured state are shared, not deep-copied.
func (c *Chain[R, K]) Clone() *Chain[R, K] {
	c.mu.RLock()
	defer c.mu.RUnlock()
	out := &Chain[R, K]{
		graph:    *c.graph.Clone(),
		handlers: make(map[K]entry[R, K], len(c.handlers)),
		opts:     c.opts,
	}
	for k, e := range c.handlers {
		out.handlers[k] = e
	}
	return out
}

// Join combines independent snapshots of the receiver and other chains, in
// argument order. Nil chains are skipped. The receiver's ordering option
// applies to the result; the inputs remain unchanged. Duplicate registered keys
// or combined cycles return an error. Forward references may be fulfilled by
// another input or by later registration. Snapshots of separate inputs are not
// taken atomically together.
func (c *Chain[R, K]) Join(chains ...*Chain[R, K]) (*Chain[R, K], error) {
	result := c.Clone()
	graphs := make([]*graph.Graph[K], 0, len(chains))
	for _, other := range chains {
		if other == nil {
			continue
		}
		snapshot := other.Clone()
		for _, k := range snapshot.graph.Nodes() {
			e, ok := snapshot.handlers[k]
			if !ok {
				continue
			}
			if _, duplicate := result.handlers[k]; duplicate {
				return nil, fmt.Errorf("%w: %v", ErrDuplicateKey, k)
			}
			result.handlers[k] = e
		}
		graphs = append(graphs, &snapshot.graph)
	}
	if len(graphs) != 0 {
		merged, err := result.graph.Merge(graphs...)
		if err != nil {
			return nil, err
		}
		result.graph = *merged
	}
	if _, err := topsort.TopologicalSort[K](&result.graph); err != nil {
		return nil, err
	}
	return result, nil
}
