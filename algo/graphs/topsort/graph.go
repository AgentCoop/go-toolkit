// Package topsort implements directed dependency graphs and topological sorting.
package topsort

import (
	"errors"
	"fmt"
	"go-toolkit/lang/funcopt"
	"sort"
)

// Graph stores directed prerequisite-to-dependent edges. The zero value is
// ready to use. Graphs are not concurrency-safe and must not be copied after use.
type Graph[T comparable] struct {
	nodes          map[T][]T            // Outgoing edges: prerequisite → dependent
	reverseEdges   map[T]map[T]struct{} // Incoming edges: dependent → prerequisites
	insertionOrder []T                  // Tracks the order in which nodes were added
	nodeIndices    map[T]int            // Maps nodes to their insertion order index
}

// AddNode registers a node, returning ErrDuplicateNode if it already exists.
func (g *Graph[T]) AddNode(node T) error {
	if g.nodes == nil {
		g.nodes = make(map[T][]T)
		g.reverseEdges = make(map[T]map[T]struct{})
		g.nodeIndices = make(map[T]int)
	}

	if _, exists := g.nodes[node]; !exists {
		g.nodes[node] = []T{}
		g.reverseEdges[node] = make(map[T]struct{})
		g.nodeIndices[node] = len(g.insertionOrder)
		g.insertionOrder = append(g.insertionOrder, node)
		return nil
	} else {
		return ErrDuplicateNode
	}
}

func (g *Graph[T]) RemoveNode(node T) error {
	if !g.HasNode(node) {
		return fmt.Errorf("node %v does not exist", node)
	}

	// Remove all outgoing edges (dependencies)
	for _, dep := range g.nodes[node] {
		delete(g.reverseEdges[dep], node)
	}

	// Remove all incoming edges (reverse dependencies)
	for dependent := range g.reverseEdges[node] {
		dependencies := g.nodes[dependent]
		for i, n := range dependencies {
			if n == node {
				g.nodes[dependent] = append(dependencies[:i], dependencies[i+1:]...)
				break
			}
		}
	}

	delete(g.nodes, node)
	delete(g.reverseEdges, node)
	i := g.nodeIndices[node]
	copy(g.insertionOrder[i:], g.insertionOrder[i+1:])
	var zero T
	g.insertionOrder[len(g.insertionOrder)-1] = zero
	g.insertionOrder = g.insertionOrder[:len(g.insertionOrder)-1]
	delete(g.nodeIndices, node)
	for j := i; j < len(g.insertionOrder); j++ {
		g.nodeIndices[g.insertionOrder[j]] = j
	}
	return nil
}

func (g *Graph[T]) HasNode(node T) bool {
	_, exists := g.nodes[node]
	return exists
}

// Nodes returns a snapshot in insertion order.
func (g *Graph[T]) Nodes() []T {
	return append([]T(nil), g.insertionOrder...)
}

// AdjacencyList returns a detached snapshot of all outgoing edges.
func (g *Graph[T]) AdjacencyList() map[T][]T {
	out := make(map[T][]T, len(g.nodes))
	for n, edges := range g.nodes {
		out[n] = append([]T(nil), edges...)
	}
	return out
}

// AddDependency adds an edge before -> after. Duplicate edges are idempotent.
func (g *Graph[T]) AddDependency(before, after T, opts ...funcopt.Option[AddDependencyOptions]) error {
	addOpts := AddDependencyOptions{}
	funcopt.Apply(&addOpts, opts...)
	if (!g.HasNode(before) || !g.HasNode(after)) && !addOpts.loose {
		return ErrNodeNotFound
	}

	if !g.HasNode(before) {
		_ = g.AddNode(before)
	}
	if !g.HasNode(after) {
		_ = g.AddNode(after)
	}

	// Avoid duplicate edges
	for _, dep := range g.nodes[before] {
		if dep == after {
			return nil
		}
	}

	g.nodes[before] = append(g.nodes[before], after)

	if _, exists := g.reverseEdges[after]; !exists {
		g.reverseEdges[after] = make(map[T]struct{})
	}
	g.reverseEdges[after][before] = struct{}{} // Track reverse dependency
	return nil
}

func (g *Graph[T]) RemoveDependency(before T, after T) error {
	if !g.HasNode(before) || !g.HasNode(after) {
		return fmt.Errorf("one or both nodes do not exist")
	}

	dependencies := g.nodes[before]
	for i, dep := range dependencies {
		if dep == after {
			g.nodes[before] = append(dependencies[:i], dependencies[i+1:]...)
			delete(g.reverseEdges[after], before)
			return nil
		}
	}

	return fmt.Errorf("dependency does not exist")
}

// Dependencies returns outgoing neighbors, for compatibility with the original API.
func (g *Graph[T]) Dependencies(node T) []T {
	return append([]T(nil), g.nodes[node]...)
}

// Dependents returns incoming neighbors, for compatibility with the original API.
func (g *Graph[T]) Dependents(node T) []T {
	dependents := make([]T, 0, len(g.reverseEdges[node]))
	for dep := range g.reverseEdges[node] {
		dependents = append(dependents, dep)
	}
	sort.Slice(dependents, func(i, j int) bool { return g.nodeIndices[dependents[i]] < g.nodeIndices[dependents[j]] })
	return dependents
}

// Successors returns outgoing neighbors (dependents of node).
func (g *Graph[T]) Successors(node T) []T { return g.Dependencies(node) }

// TopologicalSort returns a deterministic prerequisite-first order.
func (g *Graph[T]) TopologicalSort() ([]T, error) { return TopologicalSort[T](g) }

// DFS-based cycle detection.
func (g *Graph[T]) HasCycle() bool {
	visited := make(map[T]bool)
	recursionStack := make(map[T]bool)

	var hasCycleUtil func(T) bool
	hasCycleUtil = func(node T) bool {
		if recursionStack[node] {
			return true
		}
		if visited[node] {
			return false
		}

		visited[node] = true
		recursionStack[node] = true

		for _, dep := range g.nodes[node] {
			if hasCycleUtil(dep) {
				return true
			}
		}

		recursionStack[node] = false
		return false
	}

	for _, node := range g.insertionOrder {
		if hasCycleUtil(node) {
			return true
		}
	}

	return false
}

// Clone copies the graph structure; node values are copied shallowly.
func (g *Graph[T]) Clone() *Graph[T] {
	// Create new maps with same capacity
	nodes := make(map[T][]T, len(g.nodes))
	reverseEdges := make(map[T]map[T]struct{}, len(g.reverseEdges))
	insertionOrder := make([]T, len(g.insertionOrder))
	nodeIndices := make(map[T]int, len(g.nodeIndices))

	// Deep copy nodes and edges
	for k, v := range g.nodes {
		nodes[k] = append([]T(nil), v...)
	}

	// Deep copy reverse edges
	for k, v := range g.reverseEdges {
		reverseEdges[k] = make(map[T]struct{}, len(v))
		for node := range v {
			reverseEdges[k][node] = struct{}{}
		}
	}

	// Copy insertion order
	copy(insertionOrder, g.insertionOrder)

	// Copy node indices
	for k, v := range g.nodeIndices {
		nodeIndices[k] = v
	}

	return &Graph[T]{
		nodes:          nodes,
		reverseEdges:   reverseEdges,
		insertionOrder: insertionOrder,
		nodeIndices:    nodeIndices,
	}
}

// Merge returns a new graph containing the receiver and the supplied graphs.
// Node insertion order is preserved and duplicate edges are coalesced.
func (g *Graph[T]) Merge(graphs ...*Graph[T]) (*Graph[T], error) {
	merged := g.Clone()
	for _, other := range graphs {
		if other == nil {
			return nil, fmt.Errorf("%w: nil graph", ErrGraphDependency)
		}
		for _, n := range other.insertionOrder {
			if !merged.HasNode(n) {
				_ = merged.AddNode(n)
			}
		}
		for _, from := range other.insertionOrder {
			for _, to := range other.nodes[from] {
				if err := merged.AddDependency(from, to); err != nil {
					return nil, err
				}
			}
		}
	}
	return merged, nil
}

// NewGraph constructs an empty dependency graph.
func NewGraph[T comparable]() *Graph[T] { return &Graph[T]{} }

// AddDependencyOptions configures edge insertion.
type AddDependencyOptions struct{ loose bool }

// WithLoose registers missing endpoints before adding the edge.
func (AddDependencyOptions) WithLoose() funcopt.Option[AddDependencyOptions] {
	return func(o *AddDependencyOptions) { o.loose = true }
}

var (
	ErrNodeNotFound    = errors.New("node not found in graph")
	ErrDuplicateNode   = errors.New("node already exists")
	ErrCycleDetected   = errors.New("cycle detected in dependency graph")
	ErrGraphDependency = errors.New("dependency graph building failed")
)
