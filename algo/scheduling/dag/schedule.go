// Package dag implements device-independent precedence-constrained scheduling.
package dag

import (
	"errors"
	"go-toolkit/algo/graphs/topsort"
)

// Assignment specifies a node and its zero-based worker lane.
type Assignment[T comparable] struct {
	Node T
	Lane int
}

var ErrInvalidWorkers = errors.New("dag: worker count must be positive")

// Schedule assigns nodes in stable topological order using unit-duration
// estimates. It minimizes estimated finish time, prefers a predecessor's
// lane on ties, then the lowest lane index. It does not execute work.
func Schedule[T comparable](g topsort.DirectedGraph[T], workers int) ([]Assignment[T], error) {
	if workers <= 0 {
		return nil, ErrInvalidWorkers
	}
	order, err := topsort.TopologicalSort[T](g)
	if err != nil {
		return nil, err
	}
	if len(order) == 0 {
		return []Assignment[T]{}, nil
	}
	workers = min(workers, len(order))
	pred := make(map[T][]T, len(order))
	for _, n := range order {
		for _, succ := range g.Successors(n) {
			pred[succ] = append(pred[succ], n)
		}
	}
	type placement struct{ lane, finish int }
	placed := make(map[T]placement, len(order))
	available := make([]int, workers)
	out := make([]Assignment[T], 0, len(order))
	for _, n := range order {
		ready := 0
		local := make(map[int]int)
		for _, p := range pred[n] {
			v := placed[p]
			ready = max(ready, v.finish)
			local[v.lane]++
		}
		best := 0
		start := max(ready, available[0])
		for lane := 1; lane < workers; lane++ {
			candidate := max(ready, available[lane])
			if candidate < start || (candidate == start && local[lane] > local[best]) {
				best, start = lane, candidate
			}
		}
		available[best] = start + 1
		placed[n] = placement{best, start + 1}
		out = append(out, Assignment[T]{n, best})
	}
	return out, nil
}
