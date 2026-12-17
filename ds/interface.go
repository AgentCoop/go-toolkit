// Package ds defines shared data structure contracts.
package ds

// ComparableItem defines a generic interface for items that can provide
// a comparable key value for use in data structures like heaps, trees, or maps.
//
// The interface is parameterized with a type parameter K that must satisfy
// Go's comparable constraint (can be compared with == and != operators).
//
// This enables type-safe comparison operations while allowing flexibility in
// the key type used for ordering.
type ComparableItem[K comparable] interface {
	// Key returns the comparable value that will be used for ordering and
	// comparison operations in the data structure.
	//
	// Implementations must ensure:
	//   - The returned key is immutable while the item is in the data structure
	//   - The key uniquely identifies the item for comparison purposes
	//   - The same item always returns the same key value
	//
	// Common key types include:
	//   - Primitive types (int, float64, string, etc.)
	//   - Structs or arrays of comparable types
	//   - Type aliases of comparable types
	Key() K
}

// IntComparableItem is a specialized version of ComparableItem
// that specifically uses int as the key type. This provides a concrete interface
// for items that use integer keys while maintaining type safety.
//
// It is equivalent to: type ComparableItem[int]
type IntComparableItem = ComparableItem[int]
