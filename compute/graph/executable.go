package graph

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"go-toolkit/compute"
	"go-toolkit/compute/stream"
)

// Executable holds an immutable schedule and allows one in-flight run.
// Distinct executables with overlapping memory require caller ordering.
// Do not copy after construction or close from a command callback.
type Executable struct {
	self      *Executable
	execution *compute.Execution
	schedule  []scheduledNode
	lanes     int

	mu        sync.Mutex
	active    *Run
	closed    bool
	closeDone chan struct{}
	closeErr  error
}

// LaneCount reports the number of stream lanes used by this schedule.
func (e *Executable) LaneCount() int {
	if e == nil || e.self != e {
		return 0
	}
	return e.lanes
}

// Submit admits commands in topological order and returns a run that owns
// completion and drainage. A non-nil run accompanying an error MUST be
// observed/closed: some work may already have been accepted.
func (e *Executable) Submit(ctx context.Context) (*Run, error) {
	if ctx == nil {
		return nil, compute.ErrInvalidContext
	}
	if e == nil || e.self != e {
		return nil, ErrInvalidGraph
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil, ErrClosed
	}
	if e.active != nil {
		e.mu.Unlock()
		return nil, ErrBusy
	}
	r := &Run{done: make(chan struct{})}
	r.self = r
	e.active = r
	e.mu.Unlock()

	if err := e.execution.Device().Validate(); err != nil {
		e.finish(r, err)
		return nil, err
	}
	for _, n := range e.schedule {
		if err := validateBinding(ctx, e.execution, n.command); err != nil {
			err = nodeError(n.id, n.command, err)
			e.finish(r, err)
			return nil, err
		}
	}
	queues := make([]*compute.Stream, 0, e.lanes)
	for i := 0; i < e.lanes; i++ {
		s, err := e.execution.NewStream(ctx)
		if err != nil {
			err = errors.Join(fmt.Errorf("compute/graph: create lane %d: %w", i, err), drain(queues, nil, nil))
			e.finish(r, err)
			return nil, err
		}
		queues = append(queues, s)
	}
	markers := make(map[NodeID]stream.Event)
	events := make([]stream.Event, 0)
	terminals := make([]stream.Event, 0, len(queues))
	var admission error
	// After this point, even a failed callback may have admitted work.
	for _, n := range e.schedule {
		if err := ctx.Err(); err != nil {
			admission = nodeError(n.id, n.command, err)
			break
		}
		s := queues[n.lane]
		for _, p := range n.wait {
			if err := s.WaitEvent(ctx, markers[p]); err != nil {
				admission = nodeError(n.id, n.command, fmt.Errorf("wait for node %d: %w", p.Index(), err))
				break
			}
		}
		if admission != nil {
			break
		}
		if err := protect(func() error { return n.command.Submit(ctx, s) }); err != nil {
			admission = nodeError(n.id, n.command, err)
			break
		}
		if n.record {
			marker, err := s.Record(ctx)
			if err != nil {
				admission = nodeError(n.id, n.command, fmt.Errorf("record: %w", err))
				break
			}
			markers[n.id] = marker
			events = append(events, marker)
		}
	}
	if admission == nil {
		for lane, s := range queues {
			marker, err := s.Record(ctx)
			if err != nil {
				admission = fmt.Errorf("compute/graph: terminal lane %d: %w", lane, err)
				break
			}
			terminals = append(terminals, marker)
			events = append(events, marker)
		}
	}
	// Cleanup is independent of the admission/wait context. Closing each
	// lane also covers partial submissions and failed terminal records.
	go func() { e.finish(r, errors.Join(admission, drain(queues, terminals, events))) }()
	return r, admission
}

func drain(queues []*compute.Stream, terminals, events []stream.Event) error {
	var errs []error
	for lane, marker := range terminals {
		if err := marker.Wait(context.Background()); err != nil {
			errs = append(errs, fmt.Errorf("compute/graph: lane %d completion: %w", lane, err))
		}
	}
	for lane, s := range queues {
		if err := s.Close(); err != nil {
			errs = append(errs, fmt.Errorf("compute/graph: lane %d drain: %w", lane, err))
		}
	}
	for _, marker := range events {
		if err := marker.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}
func (e *Executable) finish(r *Run, err error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	r.err = err
	e.active = nil
	close(r.done)
}

// Run executes and drains a graph even if the admission or wait is canceled.
func (e *Executable) Run(ctx context.Context) error {
	r, err := e.Submit(ctx)
	if r == nil {
		return err
	}
	if err != nil {
		return r.Close()
	}
	if err = r.Wait(ctx); err != nil {
		// Wait cancellation is not cancellation of accepted work.
		if ctx.Err() != nil {
			return errors.Join(err, r.Close())
		}
		return err
	}
	return nil
}

// Close rejects new runs and drains the current run. Concurrent calls return
// the same result. It never abandons admitted work.
func (e *Executable) Close() error {
	if e == nil || e.self != e {
		return nil
	}
	e.mu.Lock()
	if e.closed {
		done := e.closeDone
		e.mu.Unlock()
		<-done
		return e.closeErr
	}
	e.closed = true
	e.closeDone = make(chan struct{})
	r := e.active
	e.mu.Unlock()
	if r != nil {
		e.closeErr = r.Close()
	}
	close(e.closeDone)
	return e.closeErr
}
