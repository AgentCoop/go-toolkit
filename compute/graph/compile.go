package graph

import (
	"context"
	"fmt"

	"go-toolkit/algo/scheduling/dag"
	"go-toolkit/compute"
)

// CompileOptions controls the bounded number of independent stream lanes.
// Zero means one lane. Negative values are invalid.
type CompileOptions struct{ MaxStreams int }

// Compile validates topology, bindings and optional command preflight and
// assigns nodes to stream lanes. Existing ops still validate at submission.
func Compile(ctx context.Context, e *compute.Execution, g *Graph, opts CompileOptions) (*Executable, error) {
	if ctx == nil {
		return nil, compute.ErrInvalidContext
	}
	if e == nil || e.Device() == nil {
		return nil, compute.ErrInvalidExecution
	}
	if !g.valid() {
		return nil, ErrInvalidGraph
	}
	if opts.MaxStreams < 0 {
		return nil, ErrInvalidOptions
	}
	if err := e.Device().Validate(); err != nil {
		return nil, err
	}
	lanes := max(1, opts.MaxStreams)
	order, err := dag.Schedule[NodeID](g, lanes)
	if err != nil {
		return nil, err
	}
	schedule := make([]scheduledNode, 0, len(order))
	assigned := make(map[NodeID]int, len(order))
	laneCount := 0
	for _, a := range order {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		c := g.commands[a.Node.index]
		if err := validateBinding(ctx, e, c); err != nil {
			return nil, nodeError(a.Node, c, err)
		}
		n := scheduledNode{id: a.Node, command: c, lane: a.Lane}
		for _, p := range g.Predecessors(a.Node) {
			if assigned[p] != a.Lane {
				n.wait = append(n.wait, p)
			}
		}
		assigned[a.Node] = a.Lane
		laneCount = max(laneCount, a.Lane+1)
		schedule = append(schedule, n)
	}
	needsEvent := make(map[NodeID]bool)
	for _, n := range schedule {
		for _, p := range n.wait {
			needsEvent[p] = true
		}
	}
	for i := range schedule {
		schedule[i].record = needsEvent[schedule[i].id]
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	x := &Executable{execution: e, schedule: schedule, lanes: laneCount}
	x.self = x
	return x, nil
}

func validateBinding(ctx context.Context, e *compute.Execution, c Command) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	for i, a := range c.Accesses {
		if err := a.Region.ValidateFor(e); err != nil {
			return fmt.Errorf("access %d: %w", i, err)
		}
	}
	if c.Validate != nil {
		return protect(func() error { return c.Validate(ctx, e) })
	}
	return nil
}
func nodeError(id NodeID, c Command, err error) error {
	return fmt.Errorf("compute/graph: node %d (%s): %w", id.Index(), c.Name, err)
}

type scheduledNode struct {
	id      NodeID
	command Command
	lane    int
	wait    []NodeID
	record  bool
}
