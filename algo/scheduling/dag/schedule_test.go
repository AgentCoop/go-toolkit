package dag_test

import (
	"go-toolkit/algo/scheduling/dag"
	"go-toolkit/ds/graph"
	"reflect"
	"testing"
)

func TestForkJoin(t *testing.T) {
	g := graph.NewGraph[int]()
	for i := 0; i < 4; i++ {
		if err := g.AddNode(i); err != nil {
			t.Fatal(err)
		}
	}
	for _, edge := range [][2]int{{0, 1}, {0, 2}, {1, 3}, {2, 3}} {
		if err := g.AddDependency(edge[0], edge[1]); err != nil {
			t.Fatal(err)
		}
	}
	got, err := dag.Schedule[int](g, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, []dag.Assignment[int]{{Node: 0, Lane: 0}, {Node: 1, Lane: 0}, {Node: 2, Lane: 1}, {Node: 3, Lane: 0}}) {
		t.Fatal(got)
	}
	if _, err = dag.Schedule[int](g, 0); err == nil {
		t.Fatal("zero workers")
	}
}
