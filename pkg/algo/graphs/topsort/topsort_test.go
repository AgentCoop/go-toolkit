package topsort_test

import (
	"fmt"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go-toolkit/pkg/algo/graphs/topsort"
	"testing"
	"time"
)

func TestDependencyGraph(t *testing.T) {
	t.Run("NewGraph creates empty graph", func(t *testing.T) {
		g := topsort.NewGraph[string]()
		assert.Empty(t, g.Nodes())
	})

	t.Run("Add/Remove nodes", func(t *testing.T) {
		g := topsort.NewGraph[int]()

		g.AddNode(1)
		g.AddNode(2)
		assert.True(t, g.HasNode(1))
		assert.True(t, g.HasNode(2))
		assert.False(t, g.HasNode(3))

		nodes := g.Nodes()
		assert.Len(t, nodes, 2)
		assert.Contains(t, nodes, 1)
		assert.Contains(t, nodes, 2)

		err := g.RemoveNode(1)
		assert.NoError(t, err)
		assert.False(t, g.HasNode(1))
		assert.True(t, g.HasNode(2))

		err = g.RemoveNode(99)
		assert.Error(t, err)
	})

	t.Run("Dependency operations", func(t *testing.T) {
		g := topsort.NewGraph[string]()
		g.AddNode("A")
		g.AddNode("B")
		g.AddNode("C")

		err := g.AddDependency("A", "B")
		assert.NoError(t, err)
		err = g.AddDependency("B", "C")
		assert.NoError(t, err)

		assert.Equal(t, []string{"B"}, g.Dependencies("A"))
		assert.Equal(t, []string{"C"}, g.Dependencies("B"))
		assert.Equal(t, []string{"A"}, g.Dependents("B"))
		assert.Equal(t, []string{"B"}, g.Dependents("C"))

		err = g.AddDependency("X", "Y")
		assert.Error(t, err)

		err = g.RemoveDependency("A", "B")
		assert.NoError(t, err)
		assert.Empty(t, g.Dependencies("A"))
	})

	t.Run("Topological sort", func(t *testing.T) {
		g := topsort.NewGraph[string]()
		g.AddNode("A")
		g.AddNode("B")
		g.AddNode("C")
		g.AddNode("D")

		g.AddDependency("A", "B")
		g.AddDependency("A", "C")
		g.AddDependency("B", "D")
		g.AddDependency("C", "D")

		order, err := g.TopologicalSort()
		assert.NoError(t, err)
		assert.Len(t, order, 4)
		assert.Equal(t, "A", order[0])
		assert.Equal(t, "D", order[3])

		// Check that B comes before D
		bIndex, dIndex := -1, -1
		for i, node := range order {
			if node == "B" {
				bIndex = i
			}
			if node == "D" {
				dIndex = i
			}
		}
		assert.True(t, bIndex < dIndex)
	})

	t.Run("Cycle detection", func(t *testing.T) {
		g := topsort.NewGraph[int]()
		g.AddNode(1)
		g.AddNode(2)
		g.AddNode(3)

		g.AddDependency(1, 2)
		g.AddDependency(2, 3)
		g.AddDependency(3, 1) // Creates cycle

		assert.True(t, g.HasCycle())

		_, err := g.TopologicalSort()
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "cycle detected")
	})
}

func TestWeightedDependencyGraph(t *testing.T) {
	t.Run("NewWeightedGraph creates empty graph", func(t *testing.T) {
		g := topsort.NewWeightedGraph[string, int]()
		assert.Empty(t, g.Nodes())
	})

	t.Run("Weighted operations", func(t *testing.T) {
		g := topsort.NewWeightedGraph[string, float64]()
		g.AddNode("X")
		g.AddNode("Y")
		g.AddNode("Z")

		err := g.AddWeightedDependency("X", "Y", 3.14)
		assert.NoError(t, err)
		err = g.AddWeightedDependency("Y", "Z", 2.71)
		assert.NoError(t, err)

		weight, exists := g.GetWeight("X", "Y")
		assert.True(t, exists)
		assert.Equal(t, 3.14, weight)

		weight, exists = g.GetWeight("Y", "Z")
		assert.True(t, exists)
		assert.Equal(t, 2.71, weight)

		_, exists = g.GetWeight("X", "Z")
		assert.False(t, exists)

		// Verify dependencies work the same as unweighted
		assert.Equal(t, []string{"Y"}, g.Dependencies("X"))
		assert.Equal(t, []string{"X"}, g.Dependents("Y"))
	})

	t.Run("Mixed weighted/unweighted operations", func(t *testing.T) {
		g := topsort.NewWeightedGraph[int, string]()
		g.AddNode(1)
		g.AddNode(2)

		err := g.AddDependency(1, 2)
		assert.NoError(t, err)

		weight, exists := g.GetWeight(1, 2)
		assert.False(t, exists)
		assert.Empty(t, weight)

		err = g.AddWeightedDependency(2, 1, "priority")
		assert.NoError(t, err)

		weight, exists = g.GetWeight(2, 1)
		assert.True(t, exists)
		assert.Equal(t, "priority", weight)
	})

	t.Run("Topological sort with weights", func(t *testing.T) {
		g := topsort.NewWeightedGraph[rune, int]()
		nodes := []rune{'α', 'β', 'γ'}
		for _, n := range nodes {
			g.AddNode(n)
		}

		require.NoError(t, g.AddWeightedDependency('α', 'β', 10))
		require.NoError(t, g.AddWeightedDependency('β', 'γ', 20))

		order, err := g.TopologicalSort()
		assert.NoError(t, err)
		assert.Equal(t, []rune{'α', 'β', 'γ'}, order)
	})
}

func TestEdgeCases(t *testing.T) {
	t.Run("Empty graph operations", func(t *testing.T) {
		g := topsort.NewGraph[bool]()
		assert.False(t, g.HasCycle())

		order, err := g.TopologicalSort()
		assert.NoError(t, err)
		assert.Empty(t, order)

		err = g.RemoveNode(true)
		assert.Error(t, err)
	})

	t.Run("Duplicate nodes", func(t *testing.T) {
		g := topsort.NewGraph[string]()
		g.AddNode("A")
		g.AddNode("A") // Should be idempotent
		assert.Len(t, g.Nodes(), 1)
	})

	t.Run("Duplicate dependencies", func(t *testing.T) {
		g := topsort.NewWeightedGraph[int, string]()
		g.AddNode(1)
		g.AddNode(2)

		err := g.AddDependency(1, 2)
		assert.NoError(t, err)
		err = g.AddDependency(1, 2) // Duplicate
		assert.NoError(t, err)

		err = g.AddWeightedDependency(1, 2, "first")
		assert.NoError(t, err)
		err = g.AddWeightedDependency(1, 2, "second") // Overwrites weight
		assert.NoError(t, err)

		weight, exists := g.GetWeight(1, 2)
		assert.True(t, exists)
		assert.Equal(t, "second", weight)
	})

}

func TestIndependentNodes(t *testing.T) {
	t.Run("Single independent node", func(t *testing.T) {
		g := topsort.NewGraph[string]()
		g.AddNode("A")

		order, err := g.TopologicalSort()
		assert.NoError(t, err)
		assert.Equal(t, []string{"A"}, order)
	})

	t.Run("Mixed dependent and independent nodes", func(t *testing.T) {
		g := topsort.NewGraph[int]()
		g.AddNode(1)
		g.AddNode(2)
		g.AddNode(3)
		g.AddNode(4)

		// 1 → 2 → 3
		// 4 is independent
		g.AddDependency(1, 2)
		g.AddDependency(2, 3)

		order, err := g.TopologicalSort()
		assert.NoError(t, err)
		assert.Len(t, order, 4)

		// Verify constraints
		assertOrder(t, order, 1, 2)
		assertOrder(t, order, 2, 3)

		// 4 can appear anywhere
		assert.Contains(t, order, 4)
	})

	t.Run("All independent nodes", func(t *testing.T) {
		g := topsort.NewGraph[rune]()
		g.AddNode('α')
		g.AddNode('β')
		g.AddNode('γ')

		order, err := g.TopologicalSort()
		assert.NoError(t, err)
		assert.Len(t, order, 3)
		assert.ElementsMatch(t, []rune{'α', 'β', 'γ'}, order)
	})
}

// Helper function to assert node ordering
func assertOrder[T comparable](t *testing.T, list []T, before T, after T) {
	beforeIndex, afterIndex := -1, -1
	for i, v := range list {
		if v == before {
			beforeIndex = i
		}
		if v == after {
			afterIndex = i
		}
	}
	assert.True(t, beforeIndex < afterIndex,
		fmt.Sprintf("%v should appear before %v", before, after))
}

func TestClone(t *testing.T) {
	t.Run("Clone empty graph", func(t *testing.T) {
		g := topsort.NewGraph[string]()
		clone := g.Clone()
		assert.NotSame(t, g, clone)
		assert.Empty(t, clone.Nodes())
	})

	t.Run("Clone unweighted graph with dependencies", func(t *testing.T) {
		g := topsort.NewGraph[int]()
		g.AddNode(1)
		g.AddNode(2)
		g.AddNode(3)
		g.AddDependency(1, 2)
		g.AddDependency(2, 3)

		clone := g.Clone()
		assert.NotSame(t, g, clone)

		// Verify structure
		assert.ElementsMatch(t, []int{1, 2, 3}, clone.Nodes())
		assert.Equal(t, []int{2}, clone.Dependencies(1))
		assert.Equal(t, []int{3}, clone.Dependencies(2))
		assert.Equal(t, []int{1}, clone.Dependents(2))
		assert.Equal(t, []int{2}, clone.Dependents(3))

		// Verify independence
		clone.AddNode(4)
		assert.NotEqual(t, g.Nodes(), clone.Nodes())
	})

	t.Run("Clone weighted graph", func(t *testing.T) {
		g := topsort.NewWeightedGraph[string, float64]()
		g.AddNode("A")
		g.AddNode("B")
		g.AddWeightedDependency("A", "B", 3.14)

		clone := g.Clone().(topsort.WeightedDependencyGraph[string, float64])
		assert.NotSame(t, g, clone)

		// Verify weight
		weight, exists := clone.GetWeight("A", "B")
		assert.True(t, exists)
		assert.Equal(t, 3.14, weight)

		// Verify independence
		clone.AddWeightedDependency("B", "A", 2.71)
		_, exists = g.GetWeight("B", "A")
		assert.False(t, exists)
	})

	t.Run("Clone maintains type information", func(t *testing.T) {
		g := topsort.NewWeightedGraph[rune, time.Duration]()
		g.AddNode('α')
		g.AddNode('β')
		g.AddWeightedDependency('α', 'β', time.Minute)

		clone := g.Clone()
		assert.IsType(t, g, clone)

		// Verify we can use the cloned graph
		dur, exists := clone.(topsort.WeightedDependencyGraph[rune, time.Duration]).GetWeight('α', 'β')
		assert.True(t, exists)
		assert.Equal(t, time.Minute, dur)
	})
}

func TestMerge(t *testing.T) {
	t.Run("Merge empty graphs", func(t *testing.T) {
		g1 := topsort.NewGraph[string]()
		g2 := topsort.NewGraph[string]()

		merged, err := g1.Merge(g2)
		assert.NoError(t, err)
		assert.Empty(t, merged.Nodes())
	})

	t.Run("Merge disjoint graphs", func(t *testing.T) {
		g1 := topsort.NewGraph[int]()
		g1.AddNode(1)
		g1.AddNode(2)
		g1.AddDependency(1, 2)

		g2 := topsort.NewGraph[int]()
		g2.AddNode(3)
		g2.AddNode(4)
		g2.AddDependency(3, 4)

		merged, err := g1.Merge(g2)
		assert.NoError(t, err)

		assert.ElementsMatch(t, []int{1, 2, 3, 4}, merged.Nodes())
		assert.Equal(t, []int{2}, merged.Dependencies(1))
		assert.Equal(t, []int{4}, merged.Dependencies(3))
	})

	t.Run("Merge overlapping graphs", func(t *testing.T) {
		g1 := topsort.NewGraph[string]()
		g1.AddNode("A")
		g1.AddNode("B")
		g1.AddDependency("A", "B")

		g2 := topsort.NewGraph[string]()
		g2.AddNode("B")
		g2.AddNode("C")
		g2.AddDependency("B", "C")

		merged, err := g1.Merge(g2)
		assert.NoError(t, err)

		assert.ElementsMatch(t, []string{"A", "B", "C"}, merged.Nodes())
		assert.Equal(t, []string{"B"}, merged.Dependencies("A"))
		assert.Equal(t, []string{"C"}, merged.Dependencies("B"))
	})

	t.Run("Merge weighted graphs with conflicting weights", func(t *testing.T) {
		g1 := topsort.NewWeightedGraph[rune, int]()
		g1.AddNode('α')
		g1.AddNode('β')
		g1.AddWeightedDependency('α', 'β', 1)

		g2 := topsort.NewWeightedGraph[rune, int]()
		g2.AddNode('α')
		g2.AddNode('β')
		g2.AddWeightedDependency('α', 'β', 2) // Overrides weight

		merged, err := g1.Merge(g2)
		assert.NoError(t, err)

		weight, exists := merged.(topsort.WeightedDependencyGraph[rune, int]).GetWeight('α', 'β')
		assert.True(t, exists)
		assert.Equal(t, 2, weight) // Last graph's weight wins
	})

	t.Run("Merge multiple graphs", func(t *testing.T) {
		g1 := topsort.NewGraph[int]()
		g1.AddNode(1)

		g2 := topsort.NewGraph[int]()
		g2.AddNode(2)
		g2.AddDependency(1, 2, topsort.AddDependencyOptions{}.WithLoose())

		g3 := topsort.NewGraph[int]()
		g3.AddNode(3)
		g3.AddDependency(2, 3, topsort.AddDependencyOptions{}.WithLoose())

		merged, err := g1.Merge(g2, g3)
		assert.NoError(t, err)

		assert.ElementsMatch(t, []int{1, 2, 3}, merged.Nodes())
		assert.Equal(t, []int{2}, merged.Dependencies(1))
		assert.Equal(t, []int{3}, merged.Dependencies(2))
	})
}
