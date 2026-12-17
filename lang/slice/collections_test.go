package slice_test

import (
	"reflect"
	"slices"
	"testing"

	"go-toolkit/lang/slice"
)

func TestCollections(t *testing.T) {
	a, b := numbers{3, 1, 3, 2, 1}, numbers{2, 4, 2, 5}
	if got := slice.Unique(a); !slices.Equal(got, []int{3, 1, 2}) {
		t.Fatal(got)
	}
	if got := slice.Union(a, b); !slices.Equal(got, []int{3, 1, 2, 4, 5}) {
		t.Fatal(got)
	}
	if got := slice.Intersection(a, b); !slices.Equal(got, []int{2}) {
		t.Fatal(got)
	}
	if got := slice.Difference(a, b); !slices.Equal(got, []int{3, 1}) {
		t.Fatal(got)
	}
	type item struct {
		id   int
		name string
	}
	in := []item{{1, "first"}, {2, "other"}, {1, "last"}}
	key := func(v item) int { return v.id }
	if got := slice.UniqueBy(in, key); !reflect.DeepEqual(got, in[:2]) {
		t.Fatal(got)
	}
	if got := slice.GroupBy(in, key); !reflect.DeepEqual(got, map[int][]item{1: {in[0], in[2]}, 2: {in[1]}}) {
		t.Fatal(got)
	}
	if got := slice.IndexBy(in, key); !reflect.DeepEqual(got, map[int]item{1: in[2], 2: in[1]}) {
		t.Fatal(got)
	}
}
