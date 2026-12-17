package registry

import (
	"fmt"
	"sync"
)

// registry implements a thread-safe key-value store using sync.Map internally.
// The zero value is ready to use but should be created via Constructor for proper initialization.
type registry[K comparable, V any] struct {
	items sync.Map // concurrent safe storage
	opts  Options  // behavior configuration
}

// Register adds or updates an item in the registry.
// This operation is thread-safe and has O(1) time complexity.
type entry[V any] struct{ value V }

func (r *registry[K, V]) Register(key K, item V) {
	if !r.TryRegister(key, item) {
		panic(fmt.Errorf("registry: item with key '%v' (type %T) already registered", key, key))
	}
}

// TryRegister atomically inserts an item, respecting the override option.
func (r *registry[K, V]) TryRegister(key K, item V) bool {
	v := entry[V]{item}
	if r.opts.allowOverride {
		r.items.Store(key, v)
		return true
	}
	_, loaded := r.items.LoadOrStore(key, v)
	return !loaded
}

// Find distinguishes absent keys from stored zero values.
func (r *registry[K, V]) Find(key K) (V, bool) {
	if v, ok := r.items.Load(key); ok {
		return v.(entry[V]).value, true
	}
	var zero V
	return zero, false
}

func (r *registry[K, V]) Lookup(key K) V {
	v, ok := r.Find(key)
	if ok || r.opts.safeLookup {
		return v
	}
	panic(fmt.Errorf("registry: item with key '%v' (type %T) not found", key, key))
}

// Remove deletes an item from the registry.
// This operation is thread-safe and idempotent (safe to call multiple times).
// Time complexity: O(1) average case
func (r *registry[K, V]) Remove(key K) {
	r.items.Delete(key)
}

// Range iterates through all key-value pairs.
// The iteration:
//   - Is thread-safe but may not reflect concurrent modifications
//   - Stops if fn returns false
//   - Has O(n) time complexity
func (r *registry[K, V]) Range(fn func(key K, value V) bool) {
	r.items.Range(func(k, v any) bool {
		return fn(k.(K), v.(entry[V]).value) // Safe due to Register type constraints
	})
}

// Count returns the current number of items in the registry.
// Time complexity: O(n) as it must scan all items
func (r *registry[K, V]) Count() int {
	count := 0
	r.items.Range(func(_, _ any) bool {
		count++
		return true
	})
	return count
}

func (r *registry[K, V]) Clear() {
	r.items.Clear()
}
