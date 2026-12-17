// Package registry implements a concurrent key-value registry.
package registry

import (
	"fmt"
	"go-toolkit/lang/funcopt"
	"sync"
)

// Registry is a concurrent key-value store. Its zero value is ready to use;
// New configures optional lookup and replacement behavior. Do not copy after use.
type Registry[K comparable, V any] struct {
	items sync.Map // concurrent safe storage
	opts  Options  // behavior configuration
}

type entry[V any] struct{ value V }

// Register inserts an item, panicking on duplicates unless overrides are enabled.

func (r *Registry[K, V]) Register(key K, item V) {
	if !r.TryRegister(key, item) {
		panic(fmt.Errorf("registry: item with key '%v' (type %T) already registered", key, key))
	}
}

// TryRegister atomically inserts an item, respecting the override option.
func (r *Registry[K, V]) TryRegister(key K, item V) bool {
	v := entry[V]{item}
	if r.opts.allowOverride {
		r.items.Store(key, v)
		return true
	}
	_, loaded := r.items.LoadOrStore(key, v)
	return !loaded
}

// Find distinguishes absent keys from stored zero values.
func (r *Registry[K, V]) Find(key K) (V, bool) {
	if v, ok := r.items.Load(key); ok {
		return v.(entry[V]).value, true
	}
	var zero V
	return zero, false
}

// Lookup returns the value, panicking if absent unless safe lookup is enabled.
func (r *Registry[K, V]) Lookup(key K) V {
	v, ok := r.Find(key)
	if ok || r.opts.safeLookup {
		return v
	}
	panic(fmt.Errorf("registry: item with key '%v' (type %T) not found", key, key))
}

// Remove deletes an item from the registry.
// This operation is thread-safe and idempotent (safe to call multiple times).
// Time complexity: O(1) average case
func (r *Registry[K, V]) Remove(key K) {
	r.items.Delete(key)
}

// Range iterates through all key-value pairs.
// The iteration:
//   - Is thread-safe but may not reflect concurrent modifications
//   - Stops if fn returns false
//   - Has O(n) time complexity
func (r *Registry[K, V]) Range(fn func(key K, value V) bool) {
	r.items.Range(func(k, v any) bool {
		return fn(k.(K), v.(entry[V]).value) // Safe due to Register type constraints
	})
}

// Count returns the current number of items in the registry.
// Time complexity: O(n) as it must scan all items
func (r *Registry[K, V]) Count() int {
	count := 0
	r.items.Range(func(_, _ any) bool {
		count++
		return true
	})
	return count
}

// Clear removes all entries.
func (r *Registry[K, V]) Clear() {
	r.items.Clear()
}

// New creates a configured Registry instance.
// Options can be passed to modify default behavior:
//   - WithSafeLookup() prevents Lookup from panicking on missing keys
func New[K comparable, V any](opts ...funcopt.Option[Options]) *Registry[K, V] {
	r := &Registry[K, V]{}
	funcopt.Apply(&r.opts, opts...)
	return r
}

// Options configures Registry behavior
type Options struct {
	safeLookup    bool // returns zero value instead of panicking
	allowOverride bool
}

func (Options) WithSafeLookup() funcopt.Option[Options] {
	return func(o *Options) {
		o.safeLookup = true
	}
}

// WithAllowOverride configures the registry to allow overriding existing items.
// By default, registering an item with a duplicate key will panic.
// Enabling this option allows later registrations to replace existing entries
// without error.
func (Options) WithAllowOverride() funcopt.Option[Options] {
	return func(o *Options) {
		o.allowOverride = true
	}
}
