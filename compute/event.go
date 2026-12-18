package compute

import (
	"context"
	"sync"

	"go-toolkit/compute/stream"
)

// streamEvent is the runtime's ownership wrapper around the same
// stream.Event interface implemented by each provider.
type streamEvent struct {
	mu       sync.RWMutex
	device   *Device
	handle   stream.Event
	closed   bool
	closeErr error
}

func (e *streamEvent) Ready() (bool, error) {
	r := e.device.runtime
	if err := r.begin(context.Background()); err != nil {
		return false, err
	}
	defer r.active.Done()
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed {
		return false, stream.ErrClosed
	}
	return e.handle.Ready()
}

func (e *streamEvent) Wait(ctx context.Context) error {
	r := e.device.runtime
	if err := r.begin(ctx); err != nil {
		return err
	}
	defer r.active.Done()
	e.mu.RLock()
	if e.closed {
		e.mu.RUnlock()
		return stream.ErrClosed
	}
	e.mu.RUnlock()
	// The provider event arbitrates Wait racing with Close. The runtime
	// lease keeps the device alive even if the public marker is closed.
	return e.handle.Wait(ctx)
}

func (e *streamEvent) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return e.closeErr
	}
	e.closed = true
	e.closeErr = e.handle.Close()
	r := e.device.runtime
	r.mu.Lock()
	delete(r.events, e)
	r.mu.Unlock()
	return e.closeErr
}

var _ stream.Event = (*streamEvent)(nil)
