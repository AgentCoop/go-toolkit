// Package topsort implements topological ordering of directed graphs.
package topsort

import (
	"errors"
	"go-toolkit/ds/graph"
)

// Graph is a compatibility wrapper around the generic directed container.
// New code may use ds/graph and call TopologicalSort directly.
type Graph[T comparable] struct{ graph.Graph[T] }

func NewGraph[T comparable]() *Graph[T]           { return &Graph[T]{} }
func (g *Graph[T]) TopologicalSort() ([]T, error) { return TopologicalSort[T](g) }
func (g *Graph[T]) HasCycle() bool {
	_, err := g.TopologicalSort()
	return errors.Is(err, ErrCycleDetected)
}
func (g *Graph[T]) Clone() *Graph[T] {
	return &Graph[T]{Graph: *g.Graph.Clone()}
}
func (g *Graph[T]) Merge(graphs ...*Graph[T]) (*Graph[T], error) {
	bases := make([]*graph.Graph[T], len(graphs))
	for i, other := range graphs {
		if other != nil {
			bases[i] = &other.Graph
		}
	}
	out, err := g.Graph.Merge(bases...)
	if err != nil {
		return nil, err
	}
	return &Graph[T]{Graph: *out}, nil
}

type AddDependencyOptions = graph.AddDependencyOptions

var (
	ErrNodeNotFound    = graph.ErrNodeNotFound
	ErrDuplicateNode   = graph.ErrDuplicateNode
	ErrGraphDependency = graph.ErrGraphDependency
	ErrCycleDetected   = errors.New("cycle detected in dependency graph")
)
