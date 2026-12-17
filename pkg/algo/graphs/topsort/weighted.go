package topsort

import "fmt"

type weightedDependencyGraph[T comparable, W any] struct {
	*dependencyGraph[T]               // Embed the unweighted graph
	weights             map[T]map[T]W // Weights for edges
}

// Add a weighted dependency.
func (g *weightedDependencyGraph[T, W]) AddWeightedDependency(before T, after T, weight W) error {
	if err := g.AddDependency(before, after); err != nil {
		return err
	}

	if _, exists := g.weights[before]; !exists {
		g.weights[before] = make(map[T]W)
	}
	g.weights[before][after] = weight
	return nil
}

// Get the weight of a dependency (if it exists).
func (g *weightedDependencyGraph[T, W]) GetWeight(before T, after T) (W, bool) {
	if weightMap, exists := g.weights[before]; exists {
		weight, ok := weightMap[after]
		return weight, ok
	}
	var zero W
	return zero, false
}

func (g *weightedDependencyGraph[T, W]) Clone() DependencyGraph[T] {
	// Clone the base graph
	baseClone := g.dependencyGraph.Clone().(*dependencyGraph[T])

	// Deep copy weights
	weights := make(map[T]map[T]W, len(g.weights))
	for from, toMap := range g.weights {
		weights[from] = make(map[T]W, len(toMap))
		for to, weight := range toMap {
			weights[from][to] = weight
		}
	}

	return &weightedDependencyGraph[T, W]{
		dependencyGraph: baseClone,
		weights:         weights,
	}
}

func (g *weightedDependencyGraph[T, W]) Merge(graphs ...DependencyGraph[T]) (DependencyGraph[T], error) {
	// First merge the base dependency graphs
	baseGraphs := make([]DependencyGraph[T], 0, len(graphs))
	for _, graph := range graphs {
		other, ok := graph.(*weightedDependencyGraph[T, W])
		if !ok || other == nil {
			return nil, fmt.Errorf("%w: cannot merge different weighted graph implementations", ErrGraphDependency)
		}
		baseGraphs = append(baseGraphs, other.dependencyGraph)
	}

	mergedBase, err := g.dependencyGraph.Merge(baseGraphs...)
	if err != nil {
		return nil, err
	}

	merged := NewWeightedGraph[T, W]().(*weightedDependencyGraph[T, W])
	merged.dependencyGraph = mergedBase.(*dependencyGraph[T])
	merged.weights = make(map[T]map[T]W)

	// Merge weights from base graph
	for from, toMap := range g.weights {
		for to, weight := range toMap {
			if _, ok := merged.weights[from]; !ok {
				merged.weights[from] = make(map[T]W)
			}
			merged.weights[from][to] = weight
		}
	}

	// Merge weights from other graphs
	for _, graph := range graphs {
		other, ok := graph.(*weightedDependencyGraph[T, W])
		if !ok {
			return nil, fmt.Errorf("%w: cannot merge different weighted graph implementations", ErrGraphDependency)
		}

		for from, toMap := range other.weights {
			for to, weight := range toMap {
				// Last graph's weights take precedence.
				if merged.weights[from] == nil {
					merged.weights[from] = make(map[T]W)
				}
				merged.weights[from][to] = weight
			}
		}
	}

	return merged, nil
}

// RemoveDependency removes an edge and its associated weight.
func (g *weightedDependencyGraph[T, W]) RemoveDependency(before, after T) error {
	if err := g.dependencyGraph.RemoveDependency(before, after); err != nil {
		return err
	}
	delete(g.weights[before], after)
	if len(g.weights[before]) == 0 {
		delete(g.weights, before)
	}
	return nil
}

// RemoveNode removes the node, its edges and all associated weights.
func (g *weightedDependencyGraph[T, W]) RemoveNode(node T) error {
	if err := g.dependencyGraph.RemoveNode(node); err != nil {
		return err
	}
	delete(g.weights, node)
	for from, m := range g.weights {
		delete(m, node)
		if len(m) == 0 {
			delete(g.weights, from)
		}
	}
	return nil
}
