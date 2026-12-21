package connectivity_test

import (
	"go-toolkit/algo/graphs/connectivity"
	"go-toolkit/ds/graph"
	"reflect"
	"testing"
)

func TestWeakComponents(t *testing.T) {
	var g graph.Graph[int]
	for _, n := range []int{1, 2, 3, 4, 5} {
		if err := g.AddNode(n); err != nil {
			t.Fatal(err)
		}
	}
	for _, edge := range [][2]int{{3, 1}, {2, 3}, {5, 5}} {
		if err := g.AddDependency(edge[0], edge[1]); err != nil {
			t.Fatal(err)
		}
	}
	xs, err := connectivity.WeakComponents[int](&g)
	if err != nil || !reflect.DeepEqual(xs, [][]int{{1, 2, 3}, {4}, {5}}) {
		t.Fatal(xs, err)
	}
}
