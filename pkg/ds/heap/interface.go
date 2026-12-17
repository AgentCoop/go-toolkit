package heap

// Interface defines an externally synchronized, stable binary heap.
// Equivalent elements are extracted in their original insertion order.
type Interface[T any] interface {
	// Insert adds value and restores the heap property.
	// Time complexity: O(log n) amortized.
	Insert(value T)

	// Extract removes and returns the first element in comparator order.
	// Any handle associated with the removed entry becomes invalid.
	// Returns the zero value of T and false when the heap is empty.
	// Time complexity: O(log n).
	Extract() (T, bool)

	// Peek returns the first element in comparator order without removing it.
	// Returns the zero value of T and false when the heap is empty.
	// Time complexity: O(1).
	Peek() (T, bool)

	// Size returns the number of elements currently stored in the heap.
	// Time complexity: O(1).
	Size() int

	// ToSlice returns a shallow copy of the elements in internal heap order,
	// which is not necessarily sorted. Changes to the returned slice do not
	// change the heap structure, but referenced objects remain shared.
	// Time and additional space complexity: O(n).
	ToSlice() []T
}

// Indexed extends the basic heap with stable handles and maintenance operations.
// Handles identify individual insertions, including duplicate values, and remain
// valid when entries move within the heap.
type Indexed[T any] interface {
	Interface[T]

	// Push inserts value and returns an opaque handle for that insertion.
	// The handle can be used to locate, remove, update or fix the entry.
	// Time complexity: O(log n) amortized.
	Push(value T) *Handle[T]

	// Contains reports whether handle identifies a currently stored entry
	// in this heap. Nil, foreign and invalidated handles return false.
	// Time complexity: O(1).
	Contains(handle *Handle[T]) bool

	// Remove removes the entry identified by handle and restores heap order.
	// On success, the handle becomes invalid. An invalid handle returns the
	// zero value of T and false without modifying the heap.
	// Time complexity: O(log n).
	Remove(handle *Handle[T]) (T, bool)

	// Update replaces the value identified by handle and restores heap order,
	// preserving the handle and the entry's original insertion sequence.
	// Returns false without modifying the heap if the handle is invalid.
	// Time complexity: O(log n).
	Update(handle *Handle[T], value T) bool

	// Fix restores heap order after the comparison-relevant state of one
	// tracked entry changes in place. The caller must invoke Fix before
	// performing other ordering-dependent heap operations.
	// Returns false if the handle is invalid.
	// Time complexity: O(log n).
	Fix(handle *Handle[T]) bool

	// Clear removes all entries, invalidates their handles and releases
	// the backing array references while retaining the configured comparator.
	// Time complexity: O(n).
	Clear()

	// Reset discards all existing entries and their handles, then builds a
	// new heap from a shallow copy of items using the configured comparator.
	// Equivalent elements preserve their order in items. New entries are
	// untracked; Reset does not return handles for them.
	// Time complexity: O(n + m), where n is the old size and m is len(items).
	Reset(items []T)

	// ToSortedSlice returns a shallow copy of the elements in extraction
	// order, preserving FIFO ordering for equivalent elements without
	// modifying the heap or invalidating its handles.
	// Time complexity: O(n log n); additional space complexity: O(n).
	ToSortedSlice() []T
}
