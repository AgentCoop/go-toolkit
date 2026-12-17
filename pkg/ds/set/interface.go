package set

// Interface defines the contract for a thread-safe Set implementation.
// It provides basic set operations for any comparable type T.
// Set algebra uses independent snapshots; the combined result is not an atomic
// snapshot of two concurrently changing sets.
type Interface[T comparable] interface {
	// Add inserts an element into the set if it doesn't already exist
	Add(id T)

	// Remove deletes an element from the set if it exists.
	// Returns true if the element was removed, false if it didn't exist.
	Remove(id T) bool

	// Size returns the current number of elements in the set
	Size() int

	// ToSlice returns all elements in the set as a slice
	ToSlice() []T

	// Difference returns a new set containing elements in this set but not in 'other'
	Difference(other Interface[T]) Interface[T]

	// Union returns a new set containing all elements from both sets
	Union(other Interface[T]) Interface[T]

	// Contains checks if an element exists in the set
	Contains(id T) bool

	// Intersection returns a new set containing elements present in both sets
	Intersection(other Interface[T]) Interface[T]

	// Clear removes all elements from the set.
	Clear()

	// Acquire finds and removes an element from the set that satisfies the given condition.
	// It provides a thread-safe way to find, check, and remove an element atomically.
	//
	// Parameters:
	//   - cb: A callback function that tests whether an element should be acquired.
	//         The function should return true if the element matches the desired condition.
	//         The callback runs under the set write lock and must not reenter it.
	Acquire(cb func(T) bool) (T, bool)
}
