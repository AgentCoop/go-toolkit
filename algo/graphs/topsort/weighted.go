package topsort

import (
	"errors"
	"go-toolkit/ds/graph"
)

// WeightedGraph preserves the original weighted graph API.
type WeightedGraph[T comparable, W any] struct{ graph.WeightedGraph[T, W] }

func NewWeightedGraph[T comparable, W any]() *WeightedGraph[T, W] {
	return &WeightedGraph[T, W]{}
}
func (g *WeightedGraph[T, W]) TopologicalSort() ([]T, error) {
	return TopologicalSort[T](g)
}
func (g *WeightedGraph[T, W]) HasCycle() bool {
	_, err := g.TopologicalSort()
	return errors.Is(err, ErrCycleDetected)
}
func (g *WeightedGraph[T, W]) Clone() *WeightedGraph[T, W] {
	return &WeightedGraph[T, W]{WeightedGraph: *g.WeightedGraph.Clone()}
}
func (g *WeightedGraph[T, W]) Merge(graphs ...*WeightedGraph[T, W]) (*WeightedGraph[T, W], error) {
	bases := make([]*graph.WeightedGraph[T, W], len(graphs))
	for i, other := range graphs {
		if other != nil {
			bases[i] = &other.WeightedGraph
		}
	}
	out, err := g.WeightedGraph.Merge(bases...)
	if err != nil {
		return nil, err
	}
	return &WeightedGraph[T, W]{WeightedGraph: *out}, nil
}
