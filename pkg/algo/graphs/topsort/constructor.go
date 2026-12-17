package topsort

import (
	"go-toolkit/pkg/lang/funcopt"
)

// AddDependencyOptions configures how dependencies are added to the graph
type AddDependencyOptions struct {
	// When loose=true, missing endpoints are registered automatically,
	// useful when merging multiple graphs where nodes may appear later
	loose bool
}

// WithLoose enables loose dependency adding which registers missing endpoints before adding the edge
func (AddDependencyOptions) WithLoose() funcopt.Option {
	return func(o any) {
		o.(*AddDependencyOptions).loose = true
	}
}

func NewGraph[T comparable]() DependencyGraph[T] {
	return &dependencyGraph[T]{
		nodes:          make(map[T][]T),
		reverseEdges:   make(map[T]map[T]struct{}),
		insertionOrder: make([]T, 0),
		nodeIndices:    make(map[T]int),
	}
}

func NewWeightedGraph[T comparable, W any]() WeightedDependencyGraph[T, W] {
	return &weightedDependencyGraph[T, W]{
		dependencyGraph: NewGraph[T]().(*dependencyGraph[T]),
		weights:         make(map[T]map[T]W),
	}
}
