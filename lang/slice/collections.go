package slice

// Unique returns first occurrences in input order.
func Unique[S ~[]T, T comparable](in S) S {
	return UniqueBy(in, func(v T) T { return v })
}

// UniqueBy returns the first element for each key, preserving input order.
func UniqueBy[S ~[]T, T any, K comparable](in S, key func(T) K) S {
	if in == nil {
		return nil
	}
	seen := make(map[K]struct{})
	out := make(S, 0)
	for _, v := range in {
		k := key(v)
		if _, ok := seen[k]; ok {
			continue
		}
		seen[k] = struct{}{}
		out = append(out, v)
	}
	return out
}

// GroupBy groups values by key. Each group's values retain input order;
// map key iteration order is unspecified.
func GroupBy[T any, K comparable](in []T, key func(T) K) map[K][]T {
	out := make(map[K][]T)
	for _, v := range in {
		k := key(v)
		out[k] = append(out[k], v)
	}
	return out
}

// IndexBy indexes values by key. Later elements replace earlier elements
// with the same key.
func IndexBy[T any, K comparable](in []T, key func(T) K) map[K]T {
	out := make(map[K]T, len(in))
	for _, v := range in {
		out[key(v)] = v
	}
	return out
}

// Union returns distinct elements of a followed by unseen elements of b.
func Union[S ~[]T, T comparable](a, b S) S {
	if a == nil && b == nil {
		return nil
	}
	out := make(S, 0)
	seen := make(map[T]struct{})
	for _, in := range []S{a, b} {
		for _, v := range in {
			if _, ok := seen[v]; !ok {
				seen[v] = struct{}{}
				out = append(out, v)
			}
		}
	}
	return out
}

// Intersection returns distinct elements of a that also occur in b,
// preserving first occurrence order in a.
func Intersection[S ~[]T, T comparable](a, b S) S {
	if a == nil {
		return nil
	}
	lookup := make(map[T]struct{}, len(b))
	for _, v := range b {
		lookup[v] = struct{}{}
	}
	out := make(S, 0)
	for _, v := range a {
		if _, ok := lookup[v]; ok {
			out = append(out, v)
			delete(lookup, v)
		}
	}
	return out
}

// Difference returns distinct elements of a absent from b, preserving
// first occurrence order in a.
func Difference[S ~[]T, T comparable](a, b S) S {
	if a == nil {
		return nil
	}
	seen := make(map[T]struct{}, len(b))
	for _, v := range b {
		seen[v] = struct{}{}
	}
	out := make(S, 0)
	for _, v := range a {
		if _, ok := seen[v]; !ok {
			seen[v] = struct{}{}
			out = append(out, v)
		}
	}
	return out
}
