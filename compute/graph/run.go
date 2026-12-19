package graph

import (
	"context"
	"go-toolkit/compute"
)

// Run owns the completion result of one execution. It automatically drains
// private queues even if the caller cancels a wait. Do not copy it.
type Run struct {
	self *Run
	done chan struct{}
	err  error // published by closing done
}

// Ready reports final drainage and any admission or deferred execution errors.
func (r *Run) Ready() (bool, error) {
	if r == nil || r.self != r {
		return false, ErrInvalidGraph
	}
	select {
	case <-r.done:
		return true, r.err
	default:
		return false, nil
	}
}

// Wait observes completion or cancellation of the wait (not of accepted work).
func (r *Run) Wait(ctx context.Context) error {
	if ctx == nil {
		return compute.ErrInvalidContext
	}
	if r == nil || r.self != r {
		return ErrInvalidGraph
	}
	select {
	case <-r.done:
		return r.err
	default:
	}
	select {
	case <-r.done:
		return r.err
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Close waits without cancellation; all run-owned resources are released by
// the time it returns. Errors do not necessarily prove device completion.
func (r *Run) Close() error {
	if r == nil {
		return nil
	}
	return r.Wait(context.Background())
}
