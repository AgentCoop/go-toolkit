// Package connectivity contains algorithms for graph connectivity.
package connectivity

import "fmt"

// DirectedGraph is the read-only graph contract consumed by WeakComponents.
type DirectedGraph[T comparable] interface {
	Nodes() []T
	Successors(T) []T
}

// WeakComponents partitions a directed graph ignoring edge direction.
// Components and members follow original node order. The graph must remain
// unchanged during the call. Missing/duplicate node declarations are errors.
func WeakComponents[T comparable](g DirectedGraph[T]) ([][]T, error) {
	nodes := g.Nodes()
	ids := make(map[T]int, len(nodes))
	parent := make([]int, len(nodes))
	size := make([]int, len(nodes))
	for i, n := range nodes {
		if _, ok := ids[n]; ok {
			return nil, fmt.Errorf("connectivity: duplicate node %v", n)
		}
		ids[n] = i
		parent[i] = i
		size[i] = 1
	}
	find := func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	for i, n := range nodes {
		for _, v := range g.Successors(n) {
			j, ok := ids[v]
			if !ok {
				return nil, fmt.Errorf("connectivity: unknown successor %v", v)
			}
			a, b := find(i), find(j)
			if a == b {
				continue
			}
			if size[a] < size[b] {
				a, b = b, a
			}
			parent[b] = a
			size[a] += size[b]
		}
	}
	groups := map[int]int{}
	var result [][]T
	for i, n := range nodes {
		root := find(i)
		gi, ok := groups[root]
		if !ok {
			gi = len(result)
			groups[root] = gi
			result = append(result, nil)
		}
		result[gi] = append(result[gi], n)
	}
	return result, nil
}
