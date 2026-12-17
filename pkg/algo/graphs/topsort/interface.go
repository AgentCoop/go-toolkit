package topsort

import (
	"errors"
	"go-toolkit/pkg/lang/funcopt"
)

var (
	// General graph errors
	ErrNodeNotFound    = errors.New("node not found in graph")
	ErrDuplicateNode   = errors.New("node already exists")
	ErrDuplicateEdge   = errors.New("dependency already exists")
	ErrCycleDetected   = errors.New("cycle detected in dependency graph")
	ErrGraphDependency = errors.New("dependency graph building failed")

	// Weighted graph specific errors
	ErrWeightNotFound = errors.New("weight not found for edge")
)

type Graph[T comparable] interface {
	AddNode(node T) error
	RemoveNode(node T) error
	HasNode(node T) bool
	Nodes() []T
	AdjacencyList() map[T][]T
}

// DependencyGraph uses edges before -> after: before must precede after.
// For compatibility, Dependencies returns outgoing edges and Dependents
// returns incoming edges. All graph snapshots are detached. Graphs are
// not concurrency-safe; synchronize externally.
type DependencyGraph[T comparable] interface {
	Graph[T]
	AddDependency(before T, after T, opts ...funcopt.Option) error
	RemoveDependency(before T, after T) error
	Dependencies(node T) []T
	Dependents(node T) []T
	TopologicalSort() ([]T, error) // Kahn's algorithm
	HasCycle() bool                // DFS-based cycle check
	Merge(graphs ...DependencyGraph[T]) (DependencyGraph[T], error)
	Clone() DependencyGraph[T]
}

type WeightedDependencyGraph[T comparable, W any] interface {
	DependencyGraph[T]
	AddWeightedDependency(before T, after T, weight W) error
	GetWeight(before T, after T) (W, bool)
}
