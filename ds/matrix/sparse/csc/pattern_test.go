package csc_test

import (
	"reflect"
	"testing"

	"go-toolkit/ds/matrix/sparse/csc"
)

func TestCanonicalPattern(t *testing.T) {
	xs := []csc.Coordinate{{2, 1}, {0, 0}, {2, 1}, {1, 0}, {0, 3}}
	p, err := csc.NewPattern(3, 4, xs)
	if err != nil {
		t.Fatal(err)
	}
	if p.NNZ() != 4 || !reflect.DeepEqual(p.ColumnPointers(), []int{0, 2, 3, 3, 4}) || !reflect.DeepEqual(p.RowIndices(), []int{0, 1, 2, 0}) {
		t.Fatal(p.ColumnPointers(), p.RowIndices())
	}
	if n, ok := p.Slot(2, 1); !ok || n != 2 {
		t.Fatal(n, ok)
	}
	for _, x := range []csc.Coordinate{{1, 1}, {0, 2}, {-1, 0}, {0, 4}} {
		if _, ok := p.Slot(x.Row, x.Col); ok {
			t.Fatal(x)
		}
	}
	xs[0].Row = 0
	cols := p.ColumnPointers()
	cols[0] = 10
	rows := p.RowIndices()
	rows[0] = 10
	if n, ok := p.Slot(0, 0); !ok || n != 0 {
		t.Fatal(n, ok)
	}
}
func TestInvalidAndEmpty(t *testing.T) {
	for _, x := range []struct {
		r, c    int
		entries []csc.Coordinate
	}{{-1, 0, nil}, {3, 2, []csc.Coordinate{{3, 1}}}, {3, 2, []csc.Coordinate{{0, 2}}}, {3, 2, []csc.Coordinate{{-1, 0}}}} {
		if _, err := csc.NewPattern(x.r, x.c, x.entries); err == nil {
			t.Fatal(x)
		}
	}
	p, err := csc.NewPattern(0, 0, nil)
	if err != nil || p.NNZ() != 0 || !reflect.DeepEqual(p.ColumnPointers(), []int{0}) {
		t.Fatal(p, err)
	}
}
