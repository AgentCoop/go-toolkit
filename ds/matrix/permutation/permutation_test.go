package permutation

import (
	"slices"
	"testing"
)

func TestPermutation(t *testing.T) {
	indices := []int{2, 0, 1}
	p, err := New(indices)
	if err != nil {
		t.Fatal(err)
	}
	indices[0] = 0
	out := p.Indices()
	out[0] = 0
	if p.At(0) != 2 {
		t.Fatal("not immutable")
	}
	x := []string{"a", "b", "c"}
	y, err := Gather(p, x)
	if err != nil || !slices.Equal(y, []string{"c", "a", "b"}) {
		t.Fatal(y, err)
	}
	z, err := Scatter(p, y)
	if err != nil || !slices.Equal(z, x) {
		t.Fatal(z, err)
	}
	if !slices.Equal(p.Inverse().Indices(), []int{1, 2, 0}) {
		t.Fatal(p.Inverse())
	}
	for _, a := range [][]int{{0, 0}, {1}, {-1}} {
		if _, err := New(a); err == nil {
			t.Fatal(a)
		}
	}
	if _, err := Gather(p, []int{1}); err == nil {
		t.Fatal("length")
	}
}
