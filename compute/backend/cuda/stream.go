package cuda

import (
	"context"
	"errors"
	"go-toolkit/compute/stream"

	"go-toolkit/compute/backend"
)

// Native handles are borrowed only under the runtime's stream/event locks.
// The device context outlives all of them.
type nativeStream struct {
	triangularStatus   uint64
	reductionWorkspace uint64
	dev                *Device
	api                streamDriver
	handle             uintptr
	staged             []*stagedTransfer
	pendingBytes       int
}

// NewStream creates a nonblocking CUDA stream in this exact opened context.
func (d *Device) NewStream(ctx context.Context) (stream.Stream, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, backend.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	api, ok := d.api.(streamDriver)
	if !ok {
		return nil, backend.ErrUnsupportedCapability
	}
	h, err := api.createStream(d.handle)
	if err != nil {
		return nil, err
	}
	return &nativeStream{dev: d, api: api, handle: h}, nil
}

// Submit invokes the callback inline so it can submit native work.
func (s *nativeStream) Submit(fn func(stream.Stream) error) error { return fn(s) }

func (s *nativeStream) Record() (stream.Event, error) {
	h, err := s.api.recordEvent(s.dev.handle, s.handle)
	if err != nil {
		return nil, err
	}
	s.pruneTransfers()
	return &nativeEvent{dev: s.dev, api: s.api, handle: h, staged: append([]*stagedTransfer(nil), s.staged...)}, nil
}
func (s *nativeStream) WaitEvent(event stream.Event) error {
	e, ok := event.(*nativeEvent)
	if !ok || e == nil || e.dev != s.dev {
		return stream.ErrForeignEvent
	}
	e.life.RLock()
	defer e.life.RUnlock()
	if e.closed {
		return stream.ErrClosed
	}
	return s.api.waitEvent(s.dev.handle, s.handle, e.handle)
}
func (s *nativeStream) Synchronize() error {
	if err := s.api.syncStream(s.dev.handle, s.handle); err != nil {
		// A driver error is not proof of DMA completion. Keep all uncompleted
		// staging alive; Close transfers ownership to the CUDA context.
		return err
	}
	cleanup := finishTransfers(s.staged, true)
	s.staged = nil
	s.pendingBytes = 0
	return cleanup
}
func (s *nativeStream) Close() error {
	// CUDA stream destruction alone is not a completion barrier.
	err := s.Synchronize()
	if err != nil && len(s.staged) != 0 {
		s.dev.mu.Lock()
		s.dev.failedStaging = append(s.dev.failedStaging, s.staged...)
		s.dev.mu.Unlock()
		s.staged = nil
		s.pendingBytes = 0
	}
	var freeErr error
	if s.reductionWorkspace != 0 {
		s.dev.mu.Lock()
		freeErr = s.dev.api.free(s.dev.handle, s.reductionWorkspace)
		s.dev.mu.Unlock()
		s.reductionWorkspace = 0
	}
	if s.triangularStatus != 0 {
		s.dev.mu.Lock()
		freeErr = errors.Join(freeErr, s.dev.api.free(s.dev.handle, s.triangularStatus))
		s.dev.mu.Unlock()
		s.triangularStatus = 0
	}
	return errors.Join(err, freeErr, s.api.destroyStream(s.dev.handle, s.handle))
}

var _ stream.Factory = (*Device)(nil)
var _ stream.Stream = (*nativeStream)(nil)
