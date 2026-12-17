// Package set implements concurrent mathematical sets.
package set

import (
	"sync"
)

// Set is a concurrent unordered collection of unique elements.
// The zero value is ready to use. Do not copy a Set after first use.
type Set[T comparable] struct {
	mu    sync.RWMutex
	items map[T]struct{}
}

// New creates an empty set.
func New[T comparable]() *Set[T] {
	return &Set[T]{items: make(map[T]struct{})}
}

// NewFromSlice constructs a set of unique elements from items.
func NewFromSlice[T comparable](items []T) *Set[T] {
	s := New[T]()
	for _, v := range items {
		s.items[v] = struct{}{}
	}
	return s
}

// Elements is the read-only snapshot contract consumed by set algebra.
// ToSlice must return a snapshot safe for the caller to iterate.
type Elements[T comparable] interface{ ToSlice() []T }

// Add inserts an element if not already present.
func (s *Set[T]) Add(id T) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.items == nil {
		s.items = make(map[T]struct{})
	}
	s.items[id] = struct{}{}
}

// Contains checks if an ID exists in the set
func (s *Set[T]) Contains(id T) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()

	_, exists := s.items[id]
	return exists
}

// Remove deletes an element and reports whether it existed.
func (s *Set[T]) Remove(id T) bool {
	s.mu.Lock()
	defer s.mu.Unlock()

	if _, exists := s.items[id]; !exists {
		return false
	}
	delete(s.items, id)
	return true
}

// Size returns the number of unique elements.
func (s *Set[T]) Size() int {
	s.mu.RLock()
	defer s.mu.RUnlock()

	return len(s.items)
}

// Clear removes all elements.
func (s *Set[T]) Clear() {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.items = make(map[T]struct{})
}

// ToSlice returns a detached unordered snapshot.
func (s *Set[T]) ToSlice() []T {
	s.mu.RLock()
	defer s.mu.RUnlock()

	slice := make([]T, 0, len(s.items))
	for id := range s.items {
		slice = append(slice, id)
	}
	return slice
}

// Union combines independent snapshots of both sets.
func (s *Set[T]) Union(other Elements[T]) *Set[T] {
	result := New[T]()
	for _, id := range s.ToSlice() {
		result.items[id] = struct{}{}
	}
	for _, id := range other.ToSlice() {
		result.items[id] = struct{}{}
	}
	return result
}

// Intersection returns the common elements of independent snapshots.
func (s *Set[T]) Intersection(other Elements[T]) *Set[T] {
	result := New[T]()
	right := New[T]()
	for _, id := range other.ToSlice() {
		right.items[id] = struct{}{}
	}
	for _, id := range s.ToSlice() {
		if _, ok := right.items[id]; ok {
			result.items[id] = struct{}{}
		}
	}
	return result
}

// Difference returns elements in this set but not in the other snapshot.
func (s *Set[T]) Difference(other Elements[T]) *Set[T] {
	result := New[T]()
	right := New[T]()
	for _, id := range other.ToSlice() {
		right.items[id] = struct{}{}
	}
	for _, id := range s.ToSlice() {
		if _, ok := right.items[id]; !ok {
			result.items[id] = struct{}{}
		}
	}
	return result
}

// Acquire atomically finds and removes a matching element. The callback runs
// under the write lock and must not reenter the set.
func (s *Set[T]) Acquire(cb func(T) bool) (T, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for id := range s.items {
		if cb(id) {
			delete(s.items, id)
			return id, true
		}
	}
	var zero T
	return zero, false
}
