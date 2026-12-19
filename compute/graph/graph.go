package graph

import (
	dsgraph "go-toolkit/ds/graph"
	"slices"
)

// Graph is a read-only DAG snapshot with concrete borrowed operand bindings.
// Inspection is concurrency-safe. Access lists and adjacency slices are copies.
type Graph struct {
	owner    *builderIdentity
	edges    *dsgraph.Graph[NodeID]
	commands []Command
}

func (g *Graph) valid() bool { return g != nil && g.edges != nil }
func (g *Graph) contains(n NodeID) bool {
	return g.valid() && n.owner != nil && n.owner == g.owner && g.edges.HasNode(n)
}

// Nodes returns nodes in insertion order.
func (g *Graph) Nodes() []NodeID {
	if !g.valid() {
		return nil
	}
	return g.edges.Nodes()
}

// Successors returns the nodes that must execute after n.
func (g *Graph) Successors(n NodeID) []NodeID {
	if !g.contains(n) {
		return nil
	}
	return g.edges.Successors(n)
}

// Predecessors returns the nodes that must complete before n.
func (g *Graph) Predecessors(n NodeID) []NodeID {
	if !g.contains(n) {
		return nil
	}
	return g.edges.Predecessors(n)
}

// Command returns detached metadata including the trusted callback bindings.
func (g *Graph) Command(n NodeID) (Command, bool) {
	if !g.contains(n) {
		return Command{}, false
	}
	c := g.commands[n.index]
	c.Accesses = slices.Clone(c.Accesses)
	return c, true
}
