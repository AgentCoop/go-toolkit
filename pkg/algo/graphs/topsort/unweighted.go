package topsort

import (
	"errors"
	"fmt"
	"go-toolkit/pkg/lang/funcopt"
	"sort"
)

type dependencyGraph[T comparable] struct {
	nodes          map[T][]T            // Outgoing edges: prerequisite → dependent
	reverseEdges   map[T]map[T]struct{} // Incoming edges: dependent → prerequisites
	insertionOrder []T                  // Tracks the order in which nodes were added
	nodeIndices    map[T]int            // Maps nodes to their insertion order index
}

func (g *dependencyGraph[T]) AddNode(node T) error {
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

func (g *dependencyGraph[T]) RemoveNode(node T) error {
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

func (g *dependencyGraph[T]) HasNode(node T) bool {
	_, exists := g.nodes[node]
	return exists
}

// Nodes returns a snapshot in insertion order.
func (g *dependencyGraph[T]) Nodes() []T {
	return append([]T(nil), g.insertionOrder...)
}

// AdjacencyList returns a detached snapshot of all outgoing edges.
func (g *dependencyGraph[T]) AdjacencyList() map[T][]T {
	out := make(map[T][]T, len(g.nodes))
	for n, edges := range g.nodes {
		out[n] = append([]T(nil), edges...)
	}
	return out
}

func (g *dependencyGraph[T]) AddDependency(before, after T, opts ...funcopt.Option) error {
	addOpts := AddDependencyOptions{}
	funcopt.New(opts).Apply(&addOpts)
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

func (g *dependencyGraph[T]) RemoveDependency(before T, after T) error {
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

func (g *dependencyGraph[T]) Dependencies(node T) []T {
	return append([]T(nil), g.nodes[node]...)
}

func (g *dependencyGraph[T]) Dependents(node T) []T {
	dependents := make([]T, 0, len(g.reverseEdges[node]))
	for dep := range g.reverseEdges[node] {
		dependents = append(dependents, dep)
	}
	sort.Slice(dependents, func(i, j int) bool { return g.nodeIndices[dependents[i]] < g.nodeIndices[dependents[j]] })
	return dependents
}

// Kahn's algorithm for topological sort.
func (g *dependencyGraph[T]) TopologicalSort() ([]T, error) {
	inDegree := make(map[T]int)
	queue := make([]T, 0)
	result := make([]T, 0, len(g.nodes))

	// Initialize in-degree
	for node := range g.nodes {
		inDegree[node] = 0
	}
	for _, deps := range g.nodes {
		for _, dep := range deps {
			inDegree[dep]++
		}
	}

	// Collect all nodes with zero in-degree, sorted by insertion order
	zeroInDegreeNodes := make([]T, 0)
	for node := range g.nodes {
		if inDegree[node] == 0 {
			zeroInDegreeNodes = append(zeroInDegreeNodes, node)
		}
	}

	// Sort zeroInDegreeNodes by insertion order
	sort.Slice(zeroInDegreeNodes, func(i, j int) bool {
		return g.nodeIndices[zeroInDegreeNodes[i]] < g.nodeIndices[zeroInDegreeNodes[j]]
	})
	queue = append(queue, zeroInDegreeNodes...)

	// Process nodes
	for len(queue) > 0 {
		current := queue[0]
		queue = queue[1:]
		result = append(result, current)

		// Collect nodes whose in-degree becomes zero after removing current
		newZeroNodes := make([]T, 0)
		for _, dep := range g.nodes[current] {
			inDegree[dep]--
			if inDegree[dep] == 0 {
				newZeroNodes = append(newZeroNodes, dep)
			}
		}

		// Sort new zero in-degree nodes by insertion order
		sort.Slice(newZeroNodes, func(i, j int) bool {
			return g.nodeIndices[newZeroNodes[i]] < g.nodeIndices[newZeroNodes[j]]
		})
		queue = append(queue, newZeroNodes...)
	}

	// Check for cycles
	if len(result) != len(g.nodes) {
		return nil, ErrCycleDetected
	}

	return result, nil
}

// DFS-based cycle detection.
func (g *dependencyGraph[T]) HasCycle() bool {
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

func (g *dependencyGraph[T]) Clone() DependencyGraph[T] {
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

	return &dependencyGraph[T]{
		nodes:          nodes,
		reverseEdges:   reverseEdges,
		insertionOrder: insertionOrder,
		nodeIndices:    nodeIndices,
	}
}

func (g *dependencyGraph[T]) Merge(graphs ...DependencyGraph[T]) (DependencyGraph[T], error) {
	merged := NewGraph[T]().(*dependencyGraph[T])

	// Merge strategy for insertion order:
	// 1. First add nodes from the base graph (receiver) in their original order
	// 2. Then add nodes from each input graph in their original order
	// This preserves the relative ordering within each graph while concatenating the orders

	// First, add all nodes and dependencies from the base graph (receiver)
	// Add nodes in their original insertion order
	for _, node := range g.insertionOrder {
		if err := merged.AddNode(node); err != nil && !errors.Is(err, ErrDuplicateNode) {
			return nil, fmt.Errorf("failed to merge base graph: %w", err)
		}
	}

	// Add dependencies from the base graph
	for _, from := range g.insertionOrder {
		toList := g.nodes[from]
		for _, to := range toList {
			if err := merged.AddDependency(from, to, AddDependencyOptions{}.WithLoose()); err != nil && !errors.Is(err, ErrDuplicateEdge) {
				return nil, fmt.Errorf("failed to merge base dependency %v->%v: %w", from, to, err)
			}
		}
	}

	// Process each input graph
	for _, graph := range graphs {
		other, ok := graph.(*dependencyGraph[T])
		if !ok {
			return nil, fmt.Errorf("%w: cannot merge different graph implementations", ErrGraphDependency)
		}

		// Add nodes from the input graph in their original insertion order
		for _, node := range other.insertionOrder {
			if err := merged.AddNode(node); err != nil && !errors.Is(err, ErrDuplicateNode) {
				return nil, fmt.Errorf("failed to merge node %v: %w", node, err)
			}
		}

		// Add dependencies from the input graph
		for _, from := range other.insertionOrder {
			toList := other.nodes[from]
			for _, to := range toList {
				if err := merged.AddDependency(from, to, AddDependencyOptions{}.WithLoose()); err != nil && !errors.Is(err, ErrDuplicateEdge) {
					return nil, fmt.Errorf("failed to merge dependency %v->%v: %w", from, to, err)
				}
			}
		}
	}

	return merged, nil
}
