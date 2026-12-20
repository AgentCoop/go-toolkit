package dense_test

import (
	"errors"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
	"testing"
)

func TestMatrixOwnership(t *testing.T) {
	src := []int{1, 2, 3, 4}
	m, err := dense.New(2, 2, src)
	if err != nil {
		t.Fatal(err)
	}
	src[0] = 99
	if m.At(0, 0) != 1 || m.Rows() != 2 || m.Cols() != 2 {
		t.Fatal("constructor does not own storage")
	}
	m.Row(1)[0] = 9
	if !slices.Equal(m.Data(), []int{1, 2, 9, 4}) {
		t.Fatal(m.Data())
	}
	clone := m.Clone()
	clone.Set(0, 0, -1)
	if m.At(0, 0) != 1 {
		t.Fatal("clone aliases original")
	}
	if cap(m.Row(0)) != 2 {
		t.Fatal("row capacity crosses row boundary")
	}
}
func TestDimensions(t *testing.T) {
	for _, dims := range [][2]int{{0, 1}, {1, 0}, {-1, 2}, {math.MaxInt, 2}} {
		_, err := dense.Zeros[int](dims[0], dims[1])
		if !errors.Is(err, dense.ErrDimension) {
			t.Fatal(dims, err)
		}
	}
	if _, err := dense.New(2, 2, []int{1}); !errors.Is(err, dense.ErrDimension) {
		t.Fatal(err)
	}
	var z dense.Matrix[int]
	if z.Valid() {
		t.Fatal("zero must be invalid")
	}
}
