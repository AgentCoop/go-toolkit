package topsort

import (
	"fmt"
	"go-toolkit/lang/funcopt"
)

// WeightedGraph stores directed edges with optional weights. The zero value
// is ready to use. Like Graph, it requires external synchronization.
type WeightedGraph[T comparable, W any] struct {
	graph   Graph[T]
	weights map[T]map[T]W
}

// NewWeightedGraph constructs an empty weighted graph.
func NewWeightedGraph[T comparable, W any]() *WeightedGraph[T, W] {
	return &WeightedGraph[T, W]{}
}

func (g *WeightedGraph[T, W]) AddNode(n T) error             { return g.graph.AddNode(n) }
func (g *WeightedGraph[T, W]) HasNode(n T) bool              { return g.graph.HasNode(n) }
func (g *WeightedGraph[T, W]) Nodes() []T                    { return g.graph.Nodes() }
func (g *WeightedGraph[T, W]) AdjacencyList() map[T][]T      { return g.graph.AdjacencyList() }
func (g *WeightedGraph[T, W]) Dependencies(n T) []T          { return g.graph.Dependencies(n) }
func (g *WeightedGraph[T, W]) Dependents(n T) []T            { return g.graph.Dependents(n) }
func (g *WeightedGraph[T, W]) Successors(n T) []T            { return g.graph.Successors(n) }
func (g *WeightedGraph[T, W]) TopologicalSort() ([]T, error) { return g.graph.TopologicalSort() }
func (g *WeightedGraph[T, W]) HasCycle() bool                { return g.graph.HasCycle() }

// AddDependency inserts an unweighted edge; existing weights are preserved.
func (g *WeightedGraph[T, W]) AddDependency(before, after T, opts ...funcopt.Option[AddDependencyOptions]) error {
	return g.graph.AddDependency(before, after, opts...)
}

// AddWeightedDependency adds an edge or replaces its existing weight.
func (g *WeightedGraph[T, W]) AddWeightedDependency(before, after T, weight W) error {
	if err := g.AddDependency(before, after); err != nil {
		return err
	}
	g.setWeight(before, after, weight)
	return nil
}
func (g *WeightedGraph[T, W]) setWeight(before, after T, weight W) {
	if g.weights == nil {
		g.weights = make(map[T]map[T]W)
	}
	if g.weights[before] == nil {
		g.weights[before] = make(map[T]W)
	}
	g.weights[before][after] = weight
}

// GetWeight retrieves an edge's weight, if present.
func (g *WeightedGraph[T, W]) GetWeight(before, after T) (W, bool) {
	w, ok := g.weights[before][after]
	return w, ok
}

// RemoveDependency removes an edge and its weight.
func (g *WeightedGraph[T, W]) RemoveDependency(before, after T) error {
	if err := g.graph.RemoveDependency(before, after); err != nil {
		return err
	}
	delete(g.weights[before], after)
	if len(g.weights[before]) == 0 {
		delete(g.weights, before)
	}
	return nil
}

// RemoveNode removes the node, its edges and their weights.
func (g *WeightedGraph[T, W]) RemoveNode(node T) error {
	if err := g.graph.RemoveNode(node); err != nil {
		return err
	}
	delete(g.weights, node)
	for from, m := range g.weights {
		delete(m, node)
		if len(m) == 0 {
			delete(g.weights, from)
		}
	}
	return nil
}

// Clone detaches the graph and weight maps; weight values are shallow copies.
func (g *WeightedGraph[T, W]) Clone() *WeightedGraph[T, W] {
	out := &WeightedGraph[T, W]{graph: *g.graph.Clone()}
	for from, m := range g.weights {
		for to, w := range m {
			out.setWeight(from, to, w)
		}
	}
	return out
}

// Merge combines weighted graphs. Later weights override earlier weights
// for the same edge. An unweighted duplicate does not discard a weight.
func (g *WeightedGraph[T, W]) Merge(graphs ...*WeightedGraph[T, W]) (*WeightedGraph[T, W], error) {
	bases := make([]*Graph[T], 0, len(graphs))
	for _, other := range graphs {
		if other == nil {
			return nil, fmt.Errorf("%w: nil weighted graph", ErrGraphDependency)
		}
		bases = append(bases, &other.graph)
	}
	merged, err := g.graph.Merge(bases...)
	if err != nil {
		return nil, err
	}
	out := &WeightedGraph[T, W]{graph: *merged}
	all := append([]*WeightedGraph[T, W]{g}, graphs...)
	for _, other := range all {
		for from, m := range other.weights {
			for to, w := range m {
				out.setWeight(from, to, w)
			}
		}
	}
	return out, nil
}
