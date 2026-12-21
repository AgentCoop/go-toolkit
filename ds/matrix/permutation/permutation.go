// Package permutation provides immutable index permutations.
package permutation

import (
	"errors"
	"slices"
)

var ErrInvalid = errors.New("permutation: invalid indices")

// Permutation maps a new index to its corresponding old index.
type Permutation struct{ indices []int }

// New validates and copies indices.
func New(indices []int) (Permutation, error) {
	seen := make([]bool, len(indices))
	for _, i := range indices {
		if i < 0 || i >= len(indices) || seen[i] {
			return Permutation{}, ErrInvalid
		}
		seen[i] = true
	}
	return Permutation{slices.Clone(indices)}, nil
}

// Identity returns the identity permutation of size n.
func Identity(n int) Permutation {
	p := make([]int, n)
	for i := range p {
		p[i] = i
	}
	return Permutation{p}
}
func (p Permutation) Len() int       { return len(p.indices) }
func (p Permutation) At(i int) int   { return p.indices[i] }
func (p Permutation) Indices() []int { return slices.Clone(p.indices) }
func (p Permutation) Inverse() Permutation {
	r := make([]int, p.Len())
	for i, j := range p.indices {
		r[j] = i
	}
	return Permutation{r}
}

// Gather returns y[i]=x[p[i]].
func Gather[T any](p Permutation, x []T) ([]T, error) {
	if len(x) != p.Len() {
		return nil, ErrInvalid
	}
	y := make([]T, len(x))
	for i, j := range p.indices {
		y[i] = x[j]
	}
	return y, nil
}

// Scatter returns y[p[i]]=x[i].
func Scatter[T any](p Permutation, x []T) ([]T, error) {
	if len(x) != p.Len() {
		return nil, ErrInvalid
	}
	y := make([]T, len(x))
	for i, j := range p.indices {
		y[j] = x[i]
	}
	return y, nil
}
