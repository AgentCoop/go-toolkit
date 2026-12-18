package cpu

import (
	"context"
	"sync/atomic"

	"go-toolkit/compute/stream"
)

// cpuEvent is a one-shot completion marker. Closing done publishes result.
// Closing the event does not cancel accepted work or dependencies.
type cpuEvent struct {
	dev    *Device
	done   chan struct{}
	result error
	closed atomic.Bool
}

func (e *cpuEvent) Ready() (bool, error) {
	if e.closed.Load() {
		return false, stream.ErrClosed
	}
	select {
	case <-e.done:
		return true, e.result
	default:
		return false, nil
	}
}
func (e *cpuEvent) Wait(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if e.closed.Load() {
		return stream.ErrClosed
	}
	select {
	case <-e.done:
		return e.result
	case <-ctx.Done():
		return ctx.Err()
	}
}
func (e *cpuEvent) Close() error { e.closed.Store(true); return nil }

var _ stream.Event = (*cpuEvent)(nil)
