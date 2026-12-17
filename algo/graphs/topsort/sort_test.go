package topsort_test

import (
	"errors"
	"go-toolkit/algo/graphs/topsort"
	"reflect"
	"testing"
)

type readOnlyGraph struct {
	nodes []int
	edges map[int][]int
}

func (g readOnlyGraph) Nodes() []int           { return g.nodes }
func (g readOnlyGraph) Successors(n int) []int { return g.edges[n] }

func TestSortMinimalContract(t *testing.T) {
	g := readOnlyGraph{[]int{1, 2, 3, 4}, map[int][]int{1: {3, 2}, 2: {4}, 3: {4}}}
	got, err := topsort.TopologicalSort[int](g)
	if err != nil || !reflect.DeepEqual(got, []int{1, 2, 3, 4}) {
		t.Fatal(got, err)
	}
	g.edges[4] = []int{1}
	if _, err := topsort.TopologicalSort[int](g); !errors.Is(err, topsort.ErrCycleDetected) {
		t.Fatal(err)
	}
	g.edges[4] = []int{9}
	if _, err := topsort.TopologicalSort[int](g); !errors.Is(err, topsort.ErrNodeNotFound) {
		t.Fatal(err)
	}
	g.nodes = append(g.nodes, 1)
	if _, err := topsort.TopologicalSort[int](g); !errors.Is(err, topsort.ErrDuplicateNode) {
		t.Fatal(err)
	}
}

func TestConcreteZeroValueGraphs(t *testing.T) {
	var g topsort.Graph[int]
	if err := g.AddDependency(1, 2, topsort.AddDependencyOptions{}.WithLoose()); err != nil {
		t.Fatal(err)
	}
	if got, err := topsort.TopologicalSort[int](&g); err != nil || !reflect.DeepEqual(got, []int{1, 2}) {
		t.Fatal(got, err)
	}
	var w topsort.WeightedGraph[int, string]
	if err := w.AddDependency(1, 2, topsort.AddDependencyOptions{}.WithLoose()); err != nil {
		t.Fatal(err)
	}
	if err := w.AddWeightedDependency(1, 2, "weight"); err != nil {
		t.Fatal(err)
	}
	if got, err := topsort.TopologicalSort[int](&w); err != nil || !reflect.DeepEqual(got, []int{1, 2}) {
		t.Fatal(got, err)
	}
	clone := w.Clone()
	if err := clone.RemoveDependency(1, 2); err != nil {
		t.Fatal(err)
	}
	if v, ok := w.GetWeight(1, 2); !ok || v != "weight" {
		t.Fatal(v, ok)
	}
}
