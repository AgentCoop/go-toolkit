package set

import (
	"sync"
)

// set represents a thread-safe implementation of a mathematical set.
// A set is an unordered collection of unique elements of type T,
// where T must be a comparable type (satisfying the comparable constraint).
type set[T comparable] struct {
	mu    sync.RWMutex
	items map[T]struct{}
}

func newSet[T comparable]() *set[T] {
	s := &set[T]{}
	s.items = make(map[T]struct{})
	return s
}

func (s *set[T]) Add(id T) {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.items[id] = struct{}{}
}

// Contains checks if an ID exists in the set
func (s *set[T]) Contains(id T) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()

	_, exists := s.items[id]
	return exists
}

func (s *set[T]) Remove(id T) bool {
	s.mu.Lock()
	defer s.mu.Unlock()

	if _, exists := s.items[id]; !exists {
		return false
	}
	delete(s.items, id)
	return true
}

func (s *set[T]) Size() int {
	s.mu.RLock()
	defer s.mu.RUnlock()

	return len(s.items)
}

func (s *set[T]) Clear() {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.items = make(map[T]struct{})
}

func (s *set[T]) ToSlice() []T {
	s.mu.RLock()
	defer s.mu.RUnlock()

	slice := make([]T, 0, len(s.items))
	for id := range s.items {
		slice = append(slice, id)
	}
	return slice
}

// Union combines independent snapshots of both sets.
func (s *set[T]) Union(other Interface[T]) Interface[T] {
	result := newSet[T]()
	for _, id := range s.ToSlice() {
		result.items[id] = struct{}{}
	}
	for _, id := range other.ToSlice() {
		result.items[id] = struct{}{}
	}
	return result
}

func (s *set[T]) Intersection(other Interface[T]) Interface[T] {
	result := newSet[T]()
	right := newSet[T]()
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

func (s *set[T]) Difference(other Interface[T]) Interface[T] {
	result := newSet[T]()
	right := newSet[T]()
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

func (s *set[T]) Acquire(cb func(T) bool) (T, bool) {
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
