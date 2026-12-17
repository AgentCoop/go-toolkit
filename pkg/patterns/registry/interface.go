package registry

// Interface defines the contract for a thread-safe generic registry.
// K must be a comparable type (for map keys), V can be any type.
type Interface[K comparable, V any] interface {
	// Register adds or updates an item in the registry
	Register(key K, item V)

	// TryRegister returns false on a duplicate when overrides are disabled.
	TryRegister(key K, item V) bool

	// Find returns the value and whether the key exists, without panicking.
	Find(key K) (V, bool)

	// Remove deletes an item from the registry
	Remove(key K)

	// Lookup retrieves an item by its key.
	// Returns:
	//   - The stored value if found
	//   - Zero value of V if not found and lookupNoPanic=true
	//   - Panics if not found and lookupNoPanic=false
	//
	// Time complexity: O(1) average case
	Lookup(key K) V

	// Count returns the number of items in the registry
	Count() int

	// Range iterates through all items until fn returns false
	Range(fn func(key K, value V) bool)

	// Clear removes all items from the registry.
	// After calling Clear, the registry behaves as if freshly created.
	Clear()
}
