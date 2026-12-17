// Package heap implements stable comparator-based binary heaps.
// Heaps are not concurrency-safe; callers must synchronize access.
// A heap must not be copied after first use.
package heap

import "math"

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

func (h *Heap[T]) Insert(value T) { h.insert(value, nil) }
func (h *Heap[T]) Push(value T) *Handle[T] {
	p := &Handle[T]{index: len(h.array)}
	h.insert(value, p)
	return p
}

func (h *Heap[T]) Size() int { return len(h.array) }
func (h *Heap[T]) Peek() (T, bool) {
	if len(h.array) == 0 {
		var zero T
		return zero, false
	}
	return h.array[0].value, true
}
func (h *Heap[T]) Extract() (T, bool) {
	if len(h.array) == 0 {
		var zero T
		return zero, false
	}
	return h.removeAt(0), true
}

// Contains validates identity, not just the index, so foreign and stale
// handles cannot affect another entry.
func (h *Heap[T]) Contains(p *Handle[T]) bool {
	return p != nil && p.index >= 0 && p.index < len(h.array) && h.array[p.index].handle == p
}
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

// Update replaces an entry and restores its position, preserving insertion order.
func (h *Heap[T]) Update(p *Handle[T], value T) bool {
	if !h.Contains(p) {
		return false
	}
	h.array[p.index].value = value
	h.fix(p.index)
	return true
}

// Fix repairs the heap after the caller changes one tracked item's ordering key.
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

func (h *Heap[T]) ToSlice() []T {
	out := make([]T, len(h.array))
	for i, e := range h.array {
		out[i] = e.value
	}
	return out
}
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

var _ Indexed[int] = (*Heap[int])(nil)
