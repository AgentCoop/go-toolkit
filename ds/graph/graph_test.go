package graph_test

import (
	"errors"
	"go-toolkit/algo/graphs/topsort"
	"go-toolkit/ds/graph"
	"reflect"
	"testing"
)

func TestDirectedStorage(t *testing.T) {
	var g graph.Graph[int]
	if err := g.AddDependency(1, 2); !errors.Is(err, graph.ErrNodeNotFound) {
		t.Fatal(err)
	}
	if err := g.AddDependency(1, 2, graph.AddDependencyOptions{}.WithLoose()); err != nil {
		t.Fatal(err)
	}
	if err := g.AddDependency(1, 2); err != nil {
		t.Fatal(err)
	}
	if err := g.AddNode(2); !errors.Is(err, graph.ErrDuplicateNode) {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(g.Predecessors(2), []int{1}) {
		t.Fatal(g.Predecessors(2))
	}
	copy := g.Clone()
	copy.Successors(1)[0] = 9
	if err := copy.RemoveNode(2); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(g.Successors(1), []int{2}) || !copy.HasNode(1) {
		t.Fatal("storage alias")
	}
	if err := g.AddDependency(2, 1); err != nil {
		t.Fatal(err)
	}
	if _, err := topsort.TopologicalSort[int](&g); !errors.Is(err, topsort.ErrCycleDetected) {
		t.Fatal(err)
	}
}
func TestWeightedStorage(t *testing.T) {
	var g graph.WeightedGraph[int, string]
	if err := g.AddDependency(1, 2, graph.AddDependencyOptions{}.WithLoose()); err != nil {
		t.Fatal(err)
	}
	if err := g.AddWeightedDependency(1, 2, "old"); err != nil {
		t.Fatal(err)
	}
	other := g.Clone()
	if err := other.AddWeightedDependency(1, 2, "new"); err != nil {
		t.Fatal(err)
	}
	merged, err := g.Merge(other)
	if err != nil {
		t.Fatal(err)
	}
	if w, ok := merged.GetWeight(1, 2); !ok || w != "new" {
		t.Fatal(w, ok)
	}
	if w, _ := g.GetWeight(1, 2); w != "old" {
		t.Fatal(w)
	}
	if err := merged.RemoveNode(2); err != nil {
		t.Fatal(err)
	}
	if _, ok := merged.GetWeight(1, 2); ok {
		t.Fatal("stale weight")
	}
}
