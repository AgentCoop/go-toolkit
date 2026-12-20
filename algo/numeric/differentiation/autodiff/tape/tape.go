// Package tape records an append-only derivative dependency DAG in
// topological order. Edges retain operand multiplicity and order.
package tape

import (
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"slices"
)

type identity struct{ marker byte }

// ID identifies one recorded operation in one tape generation.
type ID struct {
	owner *identity
	index int
}
type entry[T any] struct {
	value   T
	parents []ID
}

// Tape is an append-only graph whose zero value is usable. Not concurrent
// safe; do not copy it after first use. All recorded parents must precede
// their consumer, so cycles and cross-tape edges cannot be constructed.
type Tape[T any] struct {
	owner   *identity
	entries []entry[T]
}

func (t *Tape[T]) Len() int { return len(t.entries) }
func (t *Tape[T]) Valid(id ID) bool {
	return t != nil && t.owner != nil && id.owner == t.owner && id.index >= 0 && id.index < len(t.entries)
}
func (t *Tape[T]) Record(value T, parents ...ID) (ID, error) {
	for _, p := range parents {
		if !t.Valid(p) {
			return ID{}, autodiff.ErrForeignValue
		}
	}
	if t.owner == nil {
		t.owner = &identity{}
	}
	id := ID{t.owner, len(t.entries)}
	t.entries = append(t.entries, entry[T]{value, slices.Clone(parents)})
	return id, nil
}
func (t *Tape[T]) Value(id ID) (T, error) {
	if !t.Valid(id) {
		var zero T
		return zero, autodiff.ErrForeignValue
	}
	return t.entries[id.index].value, nil
}

// Parents returns a detached ordered list (which may contain repeated IDs).
func (t *Tape[T]) Parents(id ID) ([]ID, error) {
	if !t.Valid(id) {
		return nil, autodiff.ErrForeignValue
	}
	return slices.Clone(t.entries[id.index].parents), nil
}

// Reverse returns the selected outputs and their transitive ancestors in
// reverse topological order. Unrelated nodes are not visited.
func (t *Tape[T]) Reverse(outputs ...ID) ([]ID, error) {
	marked := make([]bool, len(t.entries))
	for _, o := range outputs {
		if !t.Valid(o) {
			return nil, autodiff.ErrForeignValue
		}
		marked[o.index] = true
	}
	out := make([]ID, 0)
	for i := len(marked) - 1; i >= 0; i-- {
		if !marked[i] {
			continue
		}
		out = append(out, ID{t.owner, i})
		for _, p := range t.entries[i].parents {
			marked[p.index] = true
		}
	}
	return out, nil
}

// Reset releases recorded values and invalidates every previously issued ID.
func (t *Tape[T]) Reset() { t.owner = nil; t.entries = nil }
