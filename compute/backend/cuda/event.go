package cuda

import (
	"context"
	"sync"
	"time"

	"go-toolkit/compute/stream"
)

// life protects the native handle from concurrent Close; mu protects the
// completion result and exactly-once staging publication.
type nativeEvent struct {
	life      sync.RWMutex
	closed    bool
	closeErr  error
	mu        sync.Mutex
	completed bool
	result    error
	dev       *Device
	api       streamDriver
	handle    uintptr
	staged    []*stagedTransfer
}

func (e *nativeEvent) cached() (bool, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.completed, e.result
}
func (e *nativeEvent) complete() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if !e.completed {
		e.completed = true
		e.result = finishTransfers(e.staged, true)
		e.staged = nil
	}
	return e.result
}
func (e *nativeEvent) Ready() (bool, error) {
	e.life.RLock()
	defer e.life.RUnlock()
	if e.closed {
		return false, stream.ErrClosed
	}
	if ready, err := e.cached(); ready {
		return true, err
	}
	ready, err := e.api.queryEvent(e.dev.handle, e.handle)
	if ready && err == nil {
		return true, e.complete()
	}
	return ready, err
}
func (e *nativeEvent) Wait(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if ctx.Done() != nil {
		// Poll cancellable waits without holding a native handle across sleep.
		delay := 20 * time.Microsecond
		timer := time.NewTimer(delay)
		defer timer.Stop()
		// Check immediately, then back off for sustained waits. The
		// scheduler determines actual wakeup precision.
		for {
			ready, err := e.Ready()
			if ready || err != nil {
				return err
			}
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-timer.C:
				delay = min(delay*2, time.Millisecond)
				timer.Reset(delay)
			}
		}
	}
	// A native wait without cancellation avoids polling latency.
	e.life.RLock()
	defer e.life.RUnlock()
	if e.closed {
		return stream.ErrClosed
	}
	if ready, err := e.cached(); ready {
		return err
	}
	if err := e.api.syncEvent(e.dev.handle, e.handle); err != nil {
		return err
	}
	return e.complete()
}
func (e *nativeEvent) Close() error {
	e.life.Lock()
	defer e.life.Unlock()
	if e.closed {
		return e.closeErr
	}
	e.closed = true
	e.staged = nil // stream owns any still-pending staging
	e.closeErr = e.api.destroyEvent(e.dev.handle, e.handle)
	return e.closeErr
}

var _ stream.Event = (*nativeEvent)(nil)
