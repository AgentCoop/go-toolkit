package slice

import "fmt"

// Map transforms elements in order. A nil input produces nil output.
func Map[I, O any](in []I, fn func(I) O) []O {
	if in == nil {
		return nil
	}
	out := make([]O, len(in))
	for i, v := range in {
		out[i] = fn(v)
	}
	return out
}

// MapErr transforms elements in order, stopping at the first error. On error
// no partial result is returned and the error identifies the element index.
func MapErr[I, O any](in []I, fn func(I) (O, error)) ([]O, error) {
	if in == nil {
		return nil, nil
	}
	out := make([]O, len(in))
	for i, v := range in {
		mapped, err := fn(v)
		if err != nil {
			return nil, fmt.Errorf("slice: element %d: %w", i, err)
		}
		out[i] = mapped
	}
	return out, nil
}

// FlatMap transforms each element into a slice and concatenates the results.
func FlatMap[I, O any](in []I, fn func(I) []O) []O {
	if in == nil {
		return nil
	}
	out := make([]O, 0)
	for _, v := range in {
		out = append(out, fn(v)...)
	}
	return out
}

// Filter copies matching elements, preserving order and the named slice type.
func Filter[S ~[]T, T any](in S, predicate func(T) bool) S {
	if in == nil {
		return nil
	}
	out := make(S, 0)
	for _, v := range in {
		if predicate(v) {
			out = append(out, v)
		}
	}
	return out
}

// FilterInPlace compacts matching elements into the original backing array,
// preserves order, and clears discarded slots. Keep the returned slice.
func FilterInPlace[S ~[]T, T any](in S, predicate func(T) bool) S {
	n := 0
	for _, v := range in {
		if predicate(v) {
			in[n] = v
			n++
		}
	}
	clear(in[n:])
	return in[:n]
}

// Reduce folds elements from left to right, starting with initial.
func Reduce[T, A any](in []T, initial A, fn func(A, T) A) A {
	acc := initial
	for _, v := range in {
		acc = fn(acc, v)
	}
	return acc
}

// Partition splits elements into matching and nonmatching slices, preserving
// relative order in both. Each result owns its slice storage.
func Partition[S ~[]T, T any](in S, predicate func(T) bool) (S, S) {
	if in == nil {
		return nil, nil
	}
	yes, no := make(S, 0), make(S, 0)
	for _, v := range in {
		if predicate(v) {
			yes = append(yes, v)
		} else {
			no = append(no, v)
		}
	}
	return yes, no
}

// Find returns the first matching value, or the zero value and false.
func Find[T any](in []T, predicate func(T) bool) (T, bool) {
	for _, v := range in {
		if predicate(v) {
			return v, true
		}
	}
	var zero T
	return zero, false
}

// Any reports whether at least one element matches. Empty input returns false.
func Any[T any](in []T, predicate func(T) bool) bool {
	for _, v := range in {
		if predicate(v) {
			return true
		}
	}
	return false
}

// All reports whether every element matches. Empty input returns true.
func All[T any](in []T, predicate func(T) bool) bool {
	for _, v := range in {
		if !predicate(v) {
			return false
		}
	}
	return true
}

// Count counts elements matching predicate.
func Count[T any](in []T, predicate func(T) bool) int {
	n := 0
	for _, v := range in {
		if predicate(v) {
			n++
		}
	}
	return n
}

// Gather returns elements at the supplied indices, in index order.
// Repeated indices are allowed. Invalid indices return an error without a
// partial result. This is useful for permutations and subvector extraction.
func Gather[T any](in []T, indices []int) ([]T, error) {
	if indices == nil {
		return nil, nil
	}
	out := make([]T, len(indices))
	for i, index := range indices {
		if index < 0 || index >= len(in) {
			return nil, fmt.Errorf("slice: indices[%d]=%d outside [0,%d)", i, index, len(in))
		}
		out[i] = in[index]
	}
	return out, nil
}

// Pair holds corresponding values from two slices.
type Pair[A, B any] struct {
	First  A
	Second B
}

// Zip pairs corresponding elements, stopping at the shorter input.
func Zip[A, B any](a []A, b []B) []Pair[A, B] {
	n := min(len(a), len(b))
	if a == nil || b == nil {
		return nil
	}
	out := make([]Pair[A, B], n)
	for i := range out {
		out[i] = Pair[A, B]{a[i], b[i]}
	}
	return out
}
