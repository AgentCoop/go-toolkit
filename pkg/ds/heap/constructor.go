package heap

import (
	"cmp"
	"go-toolkit/pkg/ds"
)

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

func NewMaxHeap[T ds.ComparableItem[K], K cmp.Ordered]() Indexed[T] {
	return New(func(a, b T) bool { return cmp.Compare(a.Key(), b.Key()) > 0 })
}
func NewMaxHeapFromArray[T ds.ComparableItem[K], K cmp.Ordered](items []T) Indexed[T] {
	return NewFromArray(items, func(a, b T) bool { return cmp.Compare(a.Key(), b.Key()) > 0 })
}
func NewMinHeap[T ds.ComparableItem[K], K cmp.Ordered]() Indexed[T] {
	return New(func(a, b T) bool { return cmp.Compare(a.Key(), b.Key()) < 0 })
}
func NewMinHeapFromArray[T ds.ComparableItem[K], K cmp.Ordered](items []T) Indexed[T] {
	return NewFromArray(items, func(a, b T) bool { return cmp.Compare(a.Key(), b.Key()) < 0 })
}
