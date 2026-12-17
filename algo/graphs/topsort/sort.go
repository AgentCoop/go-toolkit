package topsort

import (
	"fmt"
	"sort"
)

// DirectedGraph is the read-only contract consumed by TopologicalSort.
// Nodes returns each node once in a stable order; Successors returns outgoing
// neighbors. The graph must remain unchanged for the duration of sorting.
type DirectedGraph[T comparable] interface {
	Nodes() []T
	Successors(node T) []T
}

// TopologicalSort uses Kahn's algorithm to return a prerequisite-first order.
// Ties follow the original node order among newly available nodes. A cycle
// returns ErrCycleDetected; missing or duplicate nodes are rejected.
func TopologicalSort[T comparable](g DirectedGraph[T]) ([]T, error) {
	nodes := g.Nodes()
	order := make(map[T]int, len(nodes))
	inDegree := make(map[T]int, len(nodes))
	edges := make(map[T][]T, len(nodes))
	for i, n := range nodes {
		if _, ok := order[n]; ok {
			return nil, fmt.Errorf("%w: %v", ErrDuplicateNode, n)
		}
		order[n] = i
	}
	for _, n := range nodes {
		successors := g.Successors(n)
		edges[n] = append([]T(nil), successors...)
		for _, to := range successors {
			if _, ok := order[to]; !ok {
				return nil, fmt.Errorf("%w: %v", ErrNodeNotFound, to)
			}
			inDegree[to]++
		}
	}
	queue := make([]T, 0, len(nodes))
	result := make([]T, 0, len(nodes))
	for _, n := range nodes {
		if inDegree[n] == 0 {
			queue = append(queue, n)
		}
	}
	for head := 0; head < len(queue); head++ {
		n := queue[head]
		result = append(result, n)
		start := len(queue)
		for _, to := range edges[n] {
			inDegree[to]--
			if inDegree[to] == 0 {
				queue = append(queue, to)
			}
		}
		ready := queue[start:]
		sort.Slice(ready, func(i, j int) bool { return order[ready[i]] < order[ready[j]] })
	}
	if len(result) != len(nodes) {
		return nil, ErrCycleDetected
	}
	return result, nil
}
