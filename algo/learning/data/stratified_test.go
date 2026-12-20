package data

import (
	"errors"
	"go-toolkit/algo/learning"
	"slices"
	"testing"
)

func TestStratifiedSplit(t *testing.T) {
	labels := []int{1, 1, 1, 1, 1, 0, 0, 0, 9, 9}
	a, b, err := StratifiedSplit(labels, .25, 42)
	if err != nil {
		t.Fatal(err)
	}
	c, d, err := StratifiedSplit(labels, .25, 42)
	if err != nil || !slices.Equal(a, c) || !slices.Equal(b, d) {
		t.Fatal(a, b, c, d, err)
	}
	if len(b) != 4 || len(a) != 6 {
		t.Fatal(a, b)
	}
	seen := map[int]bool{}
	for _, g := range [][]int{a, b} {
		classes := map[int]bool{}
		for _, i := range g {
			if seen[i] {
				t.Fatal(i)
			}
			seen[i] = true
			classes[labels[i]] = true
		}
		if len(classes) != 3 {
			t.Fatal(classes)
		}
	}
	_, _, err = StratifiedSplit([]int{0, 0, 1}, .2, 0)
	if !errors.Is(err, learning.ErrDimension) {
		t.Fatal(err)
	}
}
