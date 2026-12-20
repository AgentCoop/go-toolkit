package data_test

import (
	"errors"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/data"
	"go-toolkit/ds/matrix/dense"
	"slices"
	"testing"
)

func TestSplitAndBatches(t *testing.T) {
	a, b, err := data.Split(11, .25, 17)
	if err != nil {
		t.Fatal(err)
	}
	if len(a) != 8 || len(b) != 3 {
		t.Fatal(a, b)
	}
	a2, b2, err := data.Split(11, .25, 17)
	if err != nil || !slices.Equal(a, a2) || !slices.Equal(b, b2) {
		t.Fatal("nondeterministic")
	}
	all := append(slices.Clone(a), b...)
	slices.Sort(all)
	for i, v := range all {
		if i != v {
			t.Fatal("lost or duplicated sample", all)
		}
	}
	if _, _, err = data.Split(1, .5, 0); !errors.Is(err, learning.ErrDimension) {
		t.Fatal(err)
	}
	if _, _, err = data.Split(2, 1, 0); !errors.Is(err, learning.ErrInvalidOption) {
		t.Fatal(err)
	}
	batches, err := data.Batches(5, 2, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(batches) != 3 || !slices.Equal(batches[0], []int{0, 1}) || !slices.Equal(batches[2], []int{4}) {
		t.Fatal(batches)
	}
	x, err := dense.New(3, 2, []int{1, 2, 3, 4, 5, 6})
	if err != nil {
		t.Fatal(err)
	}
	y, err := data.SelectRows(x, []int{2, 0, 2})
	if err != nil || !slices.Equal(y.Data(), []int{5, 6, 1, 2, 5, 6}) {
		t.Fatal(y.Data(), err)
	}
	y.Set(0, 0, 7)
	if x.At(2, 0) != 5 {
		t.Fatal("selection aliases")
	}
	labels, err := data.Select([]string{"a", "b", "c"}, []int{2, 0})
	if err != nil || !slices.Equal(labels, []string{"c", "a"}) {
		t.Fatal(labels, err)
	}
	if _, err = data.SelectRows(x, []int{3}); !errors.Is(err, learning.ErrDimension) {
		t.Fatal(err)
	}
}
