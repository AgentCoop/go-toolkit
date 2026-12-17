// Package slice provides generic slice transformations and utilities beyond
// the standard slices package. Unless explicitly documented as in-place,
// functions returning slices allocate independent slice storage (shallow copies).
package slice

import (
	"crypto/rand"
	"fmt"
	"slices"
)

// Contains reports whether needle occurs in haystack.
// Prefer slices.Contains in new code; retained for migration from mesh-master.
func Contains[T comparable](haystack []T, needle T) bool {
	return slices.Contains(haystack, needle)
}

// InsertBefore inserts newEl at idx in a new slice. idx may equal len(in).
// Panics if idx is outside [0,len(in)].
func InsertBefore[T any](in []T, newEl T, idx int) []T {
	if idx < 0 || idx > len(in) {
		panic("slice: insertion index out of bounds")
	}
	out := make([]T, len(in)+1)
	copy(out, in[:idx])
	out[idx] = newEl
	copy(out[idx+1:], in[idx:])
	return out
}

// InsertAfter inserts after idx in a new slice. For compatibility with
// mesh-master, negative indices and indices at or beyond the last element append.
func InsertAfter[T any](in []T, newEl T, idx int) []T {
	if idx < 0 || idx >= len(in)-1 {
		return InsertBefore(in, newEl, len(in))
	}
	return InsertBefore(in, newEl, idx+1)
}

// Prepend returns a new slice with item before dst.
func Prepend[T any](item T, dst []T) []T { return InsertBefore(dst, item, 0) }

// Move relocates the element at from to its final index to, preserving the
// relative order of all other elements. It modifies in in place and panics
// if either index is outside [0,len(in)).
func Move[T any](in []T, from, to int) {
	if from < 0 || from >= len(in) || to < 0 || to >= len(in) {
		panic("slice: move index out of bounds")
	}
	if from == to {
		return
	}
	v := in[from]
	if from < to {
		copy(in[from:to], in[from+1:to+1])
	} else {
		copy(in[to+1:from+1], in[to:from])
	}
	in[to] = v
}

// MoveElementAfterIndex moves the element at i immediately after the element
// originally at afterIndex, preserving the order of other elements.
// afterIndex=-1 moves to the front. Moving after itself is a no-op.
// Modifies in place; invalid indices panic.
func MoveElementAfterIndex[T any](in []T, afterIndex, i int) {
	if i < 0 || i >= len(in) || afterIndex < -1 || afterIndex >= len(in) {
		panic("slice: move index out of bounds")
	}
	if i == afterIndex {
		return
	}
	to := afterIndex
	if i > afterIndex {
		to++
	}
	Move(in, i, to)
}

// RemoveSwap removes an element in O(1), without preserving order. It replaces
// the removed slot with the last element, clears the obsolete slot to release
// references, and returns the shortened slice. Invalid indices panic.
func RemoveSwap[S ~[]T, T any](in S, index int) S {
	last := len(in) - 1
	in[index] = in[last]
	var zero T
	in[last] = zero
	return in[:last]
}

// ToAny boxes elements into a new []any, preserving nil input.
func ToAny[T any](in []T) []any { return Map(in, func(v T) any { return v }) }

// IsZero reports whether every byte is zero (including an empty slice).
// It scans the entire slice; it is not a cryptographic constant-time guarantee.
func IsZero(b []byte) bool {
	var acc byte
	for _, v := range b {
		acc |= v
	}
	return acc == 0
}

// RandomByteSlice returns n cryptographically random bytes or an error.
// A negative length is rejected.
func RandomByteSlice(n int) ([]byte, error) {
	if n < 0 {
		return nil, fmt.Errorf("slice: negative random byte length %d", n)
	}
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		return nil, fmt.Errorf("slice: random bytes: %w", err)
	}
	return b, nil
}
