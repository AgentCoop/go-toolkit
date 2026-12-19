package graph

import (
	"fmt"
	dsgraph "go-toolkit/ds/graph"
	"slices"
)

// NodeID identifies one node within its originating builder. Zero is invalid.
type NodeID struct {
	owner *builderIdentity
	index int
}
type builderIdentity struct{ _ byte }

// Index returns the zero-based insertion index, or -1 for a zero ID.
func (n NodeID) Index() int {
	if n.owner == nil {
		return -1
	}
	return n.index
}

// Builder is append-only, single-owner and not concurrency-safe. Its zero
// value is usable. Do not copy it after first use.
type Builder struct {
	self     *Builder
	owner    *builderIdentity
	edges    dsgraph.Graph[NodeID]
	commands []Command
}

func NewBuilder() *Builder { return &Builder{} }

// Add registers a command and infers memory hazards against earlier commands.
// Explicit predecessors must already belong to this builder.
func (b *Builder) Add(cmd Command, after ...NodeID) (NodeID, error) {
	if b == nil || (b.self != nil && b.self != b) {
		return NodeID{}, ErrInvalidGraph
	}
	if err := cmd.validate(); err != nil {
		return NodeID{}, err
	}
	for _, p := range after {
		if p.owner == nil || p.owner != b.owner || !b.edges.HasNode(p) {
			return NodeID{}, ErrInvalidNode
		}
	}
	if b.owner == nil {
		b.self = b
		b.owner = &builderIdentity{}
	}
	n := NodeID{b.owner, len(b.commands)}
	cmd.Accesses = slices.Clone(cmd.Accesses)
	if err := b.edges.AddNode(n); err != nil {
		return NodeID{}, err
	}
	// All predecessors exist and the new node is distinct. The graph
	// container cannot fail these insertions.
	for _, p := range after {
		_ = b.edges.AddDependency(p, n)
	}
	for i, prev := range b.commands {
		if hasHazard(prev.Accesses, cmd.Accesses) {
			_ = b.edges.AddDependency(NodeID{b.owner, i}, n)
		}
	}
	b.commands = append(b.commands, cmd)
	return n, nil
}

func hasHazard(a, b []Access) bool {
	for _, x := range a {
		for _, y := range b {
			if x.conflicts(y) {
				return true
			}
		}
	}
	return false
}

// Build returns a detached immutable snapshot; the builder may add more nodes.
func (b *Builder) Build() (*Graph, error) {
	if b == nil || (b.self != nil && b.self != b) {
		return nil, ErrInvalidGraph
	}
	commands := slices.Clone(b.commands)
	for i := range commands {
		commands[i].Accesses = slices.Clone(commands[i].Accesses)
		if err := commands[i].validate(); err != nil {
			return nil, fmt.Errorf("node %d: %w", i, err)
		}
	}
	return &Graph{owner: b.owner, edges: b.edges.Clone(), commands: commands}, nil
}
