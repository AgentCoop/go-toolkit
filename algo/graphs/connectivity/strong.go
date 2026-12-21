package connectivity

import (
	"context"
	"fmt"
	"sort"
)

// StrongComponents returns strongly connected components in topological
// order of the condensation graph (sources first). Members follow the
// input node order. Traversals use explicit stacks, not recursion.
func StrongComponents[T comparable](ctx context.Context, g DirectedGraph[T]) ([][]T, error) {
	if ctx == nil || g == nil {
		return nil, fmt.Errorf("connectivity: nil graph or context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	nodes := g.Nodes()
	ids := make(map[T]int, len(nodes))
	for i, v := range nodes {
		if _, ok := ids[v]; ok {
			return nil, fmt.Errorf("connectivity: duplicate node %v", v)
		}
		ids[v] = i
	}
	n := len(nodes)
	adj, rev := make([][]int, n), make([][]int, n)
	for i, v := range nodes {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for _, w := range g.Successors(v) {
			j, ok := ids[w]
			if !ok {
				return nil, fmt.Errorf("connectivity: unknown successor %v", w)
			}
			adj[i] = append(adj[i], j)
			rev[j] = append(rev[j], i)
		}
	}
	type frame struct{ v, next int }
	seen := make([]bool, n)
	finish := make([]int, 0, n)
	stack := make([]frame, 0)
	for root := 0; root < n; root++ {
		if seen[root] {
			continue
		}
		seen[root] = true
		stack = append(stack, frame{v: root})
		for len(stack) > 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			f := &stack[len(stack)-1]
			if f.next == len(adj[f.v]) {
				finish = append(finish, f.v)
				stack = stack[:len(stack)-1]
				continue
			}
			j := adj[f.v][f.next]
			f.next++
			if !seen[j] {
				seen[j] = true
				stack = append(stack, frame{v: j})
			}
		}
	}
	clear(seen)
	var groups [][]T
	todo := make([]int, 0)
	for k := len(finish) - 1; k >= 0; k-- {
		root := finish[k]
		if seen[root] {
			continue
		}
		seen[root] = true
		todo = append(todo, root)
		var group []int
		for len(todo) > 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			v := todo[len(todo)-1]
			todo = todo[:len(todo)-1]
			group = append(group, v)
			for _, j := range rev[v] {
				if !seen[j] {
					seen[j] = true
					todo = append(todo, j)
				}
			}
		}
		sort.Ints(group)
		component := make([]T, len(group))
		for i, j := range group {
			component[i] = nodes[j]
		}
		groups = append(groups, component)
	}
	return groups, nil
}
