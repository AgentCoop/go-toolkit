package topsort_test

import (
	"errors"
	"reflect"
	"testing"

	"go-toolkit/pkg/algo/graphs/topsort"
)

func TestGraphSnapshotsAndRemoval(t *testing.T) {
	g := topsort.NewGraph[int]()
	if err := g.AddDependency(1, 2, topsort.AddDependencyOptions{}.WithLoose()); err != nil {
		t.Fatal(err)
	}
	if err := g.AddDependency(1, 3, topsort.AddDependencyOptions{}.WithLoose()); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(g.Nodes(), []int{1, 2, 3}) {
		t.Fatal(g.Nodes())
	}
	g.AdjacencyList()[1][0] = 99
	g.Dependencies(1)[0] = 99
	if !reflect.DeepEqual(g.Dependencies(1), []int{2, 3}) {
		t.Fatal("exposed graph storage")
	}
	if err := g.RemoveNode(2); err != nil {
		t.Fatal(err)
	}
	if err := g.AddNode(2); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(g.Nodes(), []int{1, 3, 2}) {
		t.Fatal(g.Nodes())
	}
	merged, err := g.Merge()
	if err != nil || !reflect.DeepEqual(merged.Nodes(), []int{1, 3, 2}) {
		t.Fatal(merged, err)
	}
	order, err := g.TopologicalSort()
	if err != nil || !reflect.DeepEqual(order, []int{1, 2, 3}) {
		t.Fatal(order, err)
	}
}

func TestWeightedMergeAndRemoval(t *testing.T) {
	a, b := topsort.NewWeightedGraph[int, int](), topsort.NewWeightedGraph[int, int]()
	for _, g := range []topsort.WeightedDependencyGraph[int, int]{a, b} {
		for _, n := range []int{1, 2, 3} {
			if err := g.AddNode(n); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := a.AddWeightedDependency(1, 2, 4); err != nil {
		t.Fatal(err)
	}
	if err := b.AddWeightedDependency(2, 3, 5); err != nil {
		t.Fatal(err)
	}
	m, err := a.Merge(b)
	if err != nil {
		t.Fatal(err)
	}
	w := m.(topsort.WeightedDependencyGraph[int, int])
	if v, ok := w.GetWeight(2, 3); !ok || v != 5 {
		t.Fatal(v, ok)
	}
	if err := w.RemoveDependency(2, 3); err != nil {
		t.Fatal(err)
	}
	if _, ok := w.GetWeight(2, 3); ok {
		t.Fatal("stale edge weight")
	}
	if err := w.RemoveNode(2); err != nil {
		t.Fatal(err)
	}
	if _, ok := w.GetWeight(1, 2); ok {
		t.Fatal("stale node weight")
	}
	if _, err := a.Merge(topsort.NewGraph[int]()); !errors.Is(err, topsort.ErrGraphDependency) {
		t.Fatal(err)
	}
}
