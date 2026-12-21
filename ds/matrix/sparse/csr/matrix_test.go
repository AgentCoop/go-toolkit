package csr

import (
	"go-toolkit/ds/matrix/sparse/csc"
	"slices"
	"testing"
)

func TestFromCSC(t *testing.T) {
	p, err := csc.NewPattern(3, 4, []csc.Coordinate{{Row: 2, Col: 0}, {Row: 0, Col: 2}, {Row: 2, Col: 1}, {Row: 0, Col: 0}})
	if err != nil {
		t.Fatal(err)
	}
	v := []int{1, 2, 3, 4}
	m, err := FromCSC(p, v)
	if err != nil {
		t.Fatal(err)
	}
	clear(v)
	rp, ci, a := m.Arrays()
	if !slices.Equal(rp, []int{0, 2, 2, 4}) || !slices.Equal(ci, []int{0, 2, 0, 1}) || !slices.Equal(a, []int{1, 4, 2, 3}) {
		t.Fatal(rp, ci, a)
	}
	clear(a)
	clear(ci)
	clear(rp)
	k, ok := m.Slot(2, 1)
	if !ok || m.Value(k) != 3 {
		t.Fatal(k, ok)
	}
	if _, ok := m.Slot(1, 1); ok {
		t.Fatal("unexpected slot")
	}
}
func TestInvalidCSR(t *testing.T) {
	for _, rp := range [][]int{{0, 1}, {0, 2, 1}, {0, 0, 3}, {1, 1, 1}} {
		if _, err := New(2, 2, rp, []int{0}, []float64{1}); err == nil {
			t.Fatal(rp)
		}
	}
	if _, err := New(1, 2, []int{0, 2}, []int{1, 1}, []int{1, 2}); err == nil {
		t.Fatal("duplicate")
	}
	if _, err := New(1, 2, []int{0, 1}, []int{-1}, []int{1}); err == nil {
		t.Fatal("negative column")
	}
}
