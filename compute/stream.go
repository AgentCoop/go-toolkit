package compute

import (
	"context"
	"errors"
	"sync"

	"go-toolkit/compute/backend"
	"go-toolkit/compute/stream"
)

// Stream orders asynchronous operations on one exact opened device. It is
// concurrency-safe and runtime-owned; use a pointer and do not copy it.
// Callers must order conflicting accesses across streams and synchronous calls.
type Stream struct {
	mu       sync.Mutex
	exec     *Execution
	handle   stream.Stream
	closed   bool
	closeErr error
}

// NewStream asks the opened device for an independent queue. A device must
// implement stream.Factory; there is no implicit software fallback.
func (e *Execution) NewStream(ctx context.Context) (*Stream, error) {
	if e == nil || e.device == nil {
		return nil, ErrInvalidExecution
	}
	r := e.device.runtime
	if err := e.device.begin(ctx); err != nil {
		return nil, err
	}
	defer e.device.end()
	factory, ok := e.device.handle.(stream.Factory)
	if !ok {
		return nil, backend.ErrUnsupportedCapability
	}
	handle, err := factory.NewStream(ctx)
	if err != nil {
		return nil, err
	}
	if isNil(handle) {
		return nil, ErrInvalidProvider
	}
	s := &Stream{exec: e, handle: handle}
	r.mu.Lock()
	if r.closing || e.device.closing {
		r.mu.Unlock()
		return nil, errors.Join(ErrClosed, s.Close())
	}
	r.streams[s] = struct{}{}
	r.mu.Unlock()
	return s, nil
}

// Execution returns the immutable execution binding used for dispatch.
func (s *Stream) Execution() *Execution {
	if s == nil {
		return nil
	}
	return s.exec
}

// Device returns the stream's exact opened device.
func (s *Stream) Device() *Device {
	if s == nil || s.exec == nil {
		return nil
	}
	return s.exec.Device()
}

func (s *Stream) begin(ctx context.Context) error {
	if s == nil || s.exec == nil {
		return ErrInvalidExecution
	}
	return s.exec.device.begin(ctx)
}

// Submit admits a trusted, stream-aware kernel callback. Native callbacks
// enqueue inline; CPU callbacks run later in stream order. The callback must
// not retain its KernelContext or recursively submit, wait or close its own
// stream, or call runtime.Close. Cancellation controls admission only;
// accepted operations run to completion. CPU errors
// surface at markers/Close, while native submission errors return immediately.
func (s *Stream) Submit(ctx context.Context, fn func(context.Context, KernelContext) error) error {
	if fn == nil {
		return ErrNilKernel
	}
	if err := s.begin(ctx); err != nil {
		return err
	}
	defer s.exec.device.end()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return stream.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	work := ctx
	if ctx.Done() != nil {
		work = context.WithoutCancel(ctx)
	}
	submit := func(native stream.Stream) error {
		return fn(work, KernelContext{device: s.exec.device, stream: native})
	}
	if q, ok := s.handle.(stream.ContextStream); ok {
		return q.SubmitContext(ctx, submit)
	}
	return s.handle.Submit(submit)
}

// Record inserts a completion marker for all previously admitted operations.
func (s *Stream) Record(ctx context.Context) (stream.Event, error) {
	if err := s.begin(ctx); err != nil {
		return nil, err
	}
	r := s.exec.device.runtime
	defer s.exec.device.end()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, stream.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var handle stream.Event
	var err error
	if q, ok := s.handle.(stream.ContextStream); ok {
		handle, err = q.RecordContext(ctx)
	} else {
		handle, err = s.handle.Record()
	}
	if err != nil {
		return nil, err
	}
	if isNil(handle) {
		return nil, ErrInvalidProvider
	}
	e := &streamEvent{device: s.exec.device, handle: handle}
	r.mu.Lock()
	r.events[e] = struct{}{}
	r.mu.Unlock()
	return e, nil
}

// WaitEvent inserts a dependency without blocking the calling goroutine.
// Only events from the exact same opened device are accepted.
func (s *Stream) WaitEvent(ctx context.Context, event stream.Event) error {
	if err := s.begin(ctx); err != nil {
		return err
	}
	defer s.exec.device.end()
	e, ok := event.(*streamEvent)
	if !ok || e == nil || e.device != s.exec.device {
		return stream.ErrForeignEvent
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	e.mu.RLock()
	defer e.mu.RUnlock()
	if s.closed || e.closed {
		return stream.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if q, ok := s.handle.(stream.ContextStream); ok {
		return q.WaitEventContext(ctx, e.handle)
	}
	return s.handle.WaitEvent(e.handle)
}

// Synchronize waits for work submitted before the call. Cancellation only
// interrupts waiting; queued work remains valid.
func (s *Stream) Synchronize(ctx context.Context) error {
	if err := contextErr(ctx); err != nil {
		return err
	}
	// Avoid allocating a marker for an uncancellable wait.
	if ctx.Done() == nil {
		if err := s.begin(ctx); err != nil {
			return err
		}
		defer s.exec.device.end()
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.closed {
			return stream.ErrClosed
		}
		return s.handle.Synchronize()
	}
	e, err := s.Record(ctx)
	if err != nil {
		return err
	}
	return errors.Join(e.Wait(ctx), e.Close())
}

// Close rejects new submissions, drains accepted work and releases resources.
// It is idempotent and can race with runtime shutdown.
func (s *Stream) Close() error {
	if s == nil || s.exec == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return s.closeErr
	}
	s.closed = true
	s.closeErr = s.handle.Close()
	r := s.exec.device.runtime
	r.mu.Lock()
	delete(r.streams, s)
	r.mu.Unlock()
	return s.closeErr
}

// QueueStats reports queue counters when the provider exposes statistics.
func (s *Stream) QueueStats(ctx context.Context) (stream.QueueStats, error) {
	if err := s.begin(ctx); err != nil {
		return stream.QueueStats{}, err
	}
	defer s.exec.device.end()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return stream.QueueStats{}, stream.ErrClosed
	}
	q, ok := s.handle.(stream.Statistics)
	if !ok {
		return stream.QueueStats{}, backend.ErrUnsupportedCapability
	}
	return q.QueueStats(), nil
}
