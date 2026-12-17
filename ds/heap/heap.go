// Package heap implements stable comparator-based binary heaps.
// Heaps are not concurrency-safe; callers must synchronize access.
// A heap must not be copied after first use.
package heap

import (
	"cmp"
	"go-toolkit/ds"
	"math"
)

// Handle is an opaque reference to one insertion, including duplicates.
// It becomes invalid after extraction, removal, reset or clear.
// Do not copy the handle value; retain the pointer returned by Push.
type Handle[T any] struct {
	index int
}

// entry is stored inline; a handle is allocated only for tracked insertions.
type entry[T any] struct {
	value    T
	sequence uint64
	handle   *Handle[T]
}

// Heap is a stable binary heap with optional indexed insertion handles.
// Construct with New or a keyed constructor; its zero value has no comparator.
type Heap[T any] struct {
	array    []entry[T]
	before   func(a, b T) bool
	sequence uint64
}

func (h *Heap[T]) precedes(a, b entry[T]) bool {
	if h.before(a.value, b.value) {
		return true
	}
	if h.before(b.value, a.value) {
		return false
	}
	return a.sequence < b.sequence
}

func (h *Heap[T]) swap(i, j int) {
	h.array[i], h.array[j] = h.array[j], h.array[i]
	if p := h.array[i].handle; p != nil {
		p.index = i
	}
	if p := h.array[j].handle; p != nil {
		p.index = j
	}
}

func (h *Heap[T]) insert(value T, p *Handle[T]) {
	if h.sequence == math.MaxUint64 {
		panic("heap: insertion sequence exhausted")
	}
	h.array = append(h.array, entry[T]{value: value, sequence: h.sequence, handle: p})
	h.sequence++
	h.up(len(h.array) - 1)
}

// Insert adds value and restores the heap property.
// Time complexity: O(log n) amortized.
func (h *Heap[T]) Insert(value T) { h.insert(value, nil) }

// Push inserts value and returns an opaque handle for that insertion.
// The handle can be used to locate, remove, update or fix the entry.
// Time complexity: O(log n) amortized.
func (h *Heap[T]) Push(value T) *Handle[T] {
	p := &Handle[T]{index: len(h.array)}
	h.insert(value, p)
	return p
}

// Size returns the number of elements currently stored in the heap.
// Time complexity: O(1).
func (h *Heap[T]) Size() int { return len(h.array) }

// Peek returns the first element in comparator order without removing it.
// Returns the zero value of T and false when the heap is empty.
// Time complexity: O(1).
func (h *Heap[T]) Peek() (T, bool) {
	if len(h.array) == 0 {
		var zero T
		return zero, false
	}
	return h.array[0].value, true
}

// Extract removes and returns the first element in comparator order.
// Any handle associated with the removed entry becomes invalid.
// Returns the zero value of T and false when the heap is empty.
// Time complexity: O(log n).
func (h *Heap[T]) Extract() (T, bool) {
	if len(h.array) == 0 {
		var zero T
		return zero, false
	}
	return h.removeAt(0), true
}

// Contains reports whether handle identifies a currently stored entry
// in this heap. Nil, foreign and invalidated handles return false.
// Time complexity: O(1).
func (h *Heap[T]) Contains(p *Handle[T]) bool {
	return p != nil && p.index >= 0 && p.index < len(h.array) && h.array[p.index].handle == p
}

// Remove removes the entry identified by handle and restores heap order.
// On success, the handle becomes invalid. An invalid handle returns the
// zero value of T and false without modifying the heap.
// Time complexity: O(log n).
func (h *Heap[T]) Remove(p *Handle[T]) (T, bool) {
	if !h.Contains(p) {
		var zero T
		return zero, false
	}
	return h.removeAt(p.index), true
}
func (h *Heap[T]) removeAt(i int) T {
	last := len(h.array) - 1
	h.swap(i, last)
	e := h.array[last]
	if e.handle != nil {
		e.handle.index = -1
	}
	var zero entry[T]
	h.array[last] = zero
	h.array = h.array[:last]
	if i < last {
		h.fix(i)
	}
	if len(h.array) == 0 {
		h.sequence = 0
	}
	return e.value
}

// Update replaces the value identified by handle and restores heap order,
// preserving the handle and the entry's original insertion sequence.
// Returns false without modifying the heap if the handle is invalid.
// Time complexity: O(log n).
func (h *Heap[T]) Update(p *Handle[T], value T) bool {
	if !h.Contains(p) {
		return false
	}
	h.array[p.index].value = value
	h.fix(p.index)
	return true
}

// Fix restores heap order after the comparison-relevant state of one
// tracked entry changes in place. The caller must invoke Fix before
// performing other ordering-dependent heap operations.
// Returns false if the handle is invalid.
// Time complexity: O(log n).
func (h *Heap[T]) Fix(p *Handle[T]) bool {
	if !h.Contains(p) {
		return false
	}
	h.fix(p.index)
	return true
}

func (h *Heap[T]) fix(i int) {
	if i > 0 && h.precedes(h.array[i], h.array[(i-1)/2]) {
		h.up(i)
	} else {
		h.down(i)
	}
}
func (h *Heap[T]) up(i int) {
	for i > 0 {
		p := (i - 1) / 2
		if !h.precedes(h.array[i], h.array[p]) {
			return
		}
		h.swap(i, p)
		i = p
	}
}
func (h *Heap[T]) down(i int) {
	for i < len(h.array)/2 {
		child := 2*i + 1
		if child+1 < len(h.array) && h.precedes(h.array[child+1], h.array[child]) {
			child++
		}
		if !h.precedes(h.array[child], h.array[i]) {
			return
		}
		h.swap(i, child)
		i = child
	}
}

// ToSlice returns a shallow copy of the elements in internal heap order,
// which is not necessarily sorted. Changes to the returned slice do not
// change the heap structure, but referenced objects remain shared.
// Time and additional space complexity: O(n).
func (h *Heap[T]) ToSlice() []T {
	out := make([]T, len(h.array))
	for i, e := range h.array {
		out[i] = e.value
	}
	return out
}

// ToSortedSlice returns a shallow copy of the elements in extraction
// order, preserving FIFO ordering for equivalent elements without
// modifying the heap or invalidating its handles.
// Time complexity: O(n log n); additional space complexity: O(n).
func (h *Heap[T]) ToSortedSlice() []T {
	// Copy entries without handles: extraction must not mutate live handles.
	clone := New(h.before)
	clone.array = make([]entry[T], len(h.array))
	for i, e := range h.array {
		clone.array[i] = entry[T]{value: e.value, sequence: e.sequence}
	}
	out := make([]T, 0, len(h.array))
	for clone.Size() > 0 {
		v, _ := clone.Extract()
		out = append(out, v)
	}
	return out
}

// Clear removes all entries, invalidates their handles and releases
// the backing array references while retaining the configured comparator.
// Time complexity: O(n).
func (h *Heap[T]) Clear() {
	for _, e := range h.array {
		if e.handle != nil {
			e.handle.index = -1
		}
	}
	clear(h.array)
	h.array = nil
	h.sequence = 0
}

// Reset discards all existing entries and their handles, then builds a
// new heap from a shallow copy of items using the configured comparator.
// Equivalent elements preserve their order in items. New entries are
// untracked; Reset does not return handles for them.
// Time complexity: O(n + m), where n is the old size and m is len(items).
func (h *Heap[T]) Reset(items []T) {
	h.Clear()
	h.array = make([]entry[T], len(items))
	for i, v := range items {
		h.array[i] = entry[T]{value: v, sequence: uint64(i)}
	}
	h.sequence = uint64(len(items))
	for i := len(h.array)/2 - 1; i >= 0; i-- {
		h.down(i)
	}
}

// New constructs a stable heap. before(a,b) reports whether a should
// be extracted before b. It must define a strict weak ordering.
func New[T any](before func(a, b T) bool) *Heap[T] {
	if before == nil {
		panic("heap: nil comparator")
	}
	return &Heap[T]{before: before}
}

// NewFromArray copies the input slice and builds a heap in O(n).
func NewFromArray[T any](items []T, before func(a, b T) bool) *Heap[T] {
	h := New(before)
	h.Reset(items)
	return h
}

func NewMaxHeap[T ds.ComparableItem[K], K cmp.Ordered]() *Heap[T] {
	return New(func(a, b T) bool { return cmp.Compare(a.Key(), b.Key()) > 0 })
}
func NewMaxHeapFromArray[T ds.ComparableItem[K], K cmp.Ordered](items []T) *Heap[T] {
	return NewFromArray(items, func(a, b T) bool { return cmp.Compare(a.Key(), b.Key()) > 0 })
}
func NewMinHeap[T ds.ComparableItem[K], K cmp.Ordered]() *Heap[T] {
	return New(func(a, b T) bool { return cmp.Compare(a.Key(), b.Key()) < 0 })
}
func NewMinHeapFromArray[T ds.ComparableItem[K], K cmp.Ordered](items []T) *Heap[T] {
	return NewFromArray(items, func(a, b T) bool { return cmp.Compare(a.Key(), b.Key()) < 0 })
}
