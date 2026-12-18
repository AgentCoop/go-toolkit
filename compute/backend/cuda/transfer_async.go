package cuda

import (
	"errors"
	"sync"
	"sync/atomic"

	"go-toolkit/compute/backend"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/stream"
)

type transferDriver interface {
	allocPinned(ctx uintptr, size int) ([]byte, error)
	freePinned(ctx uintptr, b []byte) error
	freePinnedAfterContext(b []byte) error
	copyAsync(ctx, q uintptr, ptr uint64, b []byte, upload bool) error
}

// A staging allocation is retained by its stream until a completion marker
// or Close proves the DMA is finished. Native code never retains Go memory.
type stagedTransfer struct {
	once      sync.Once
	completed atomic.Bool
	api       transferDriver
	ctx       uintptr
	pinned    []byte
	dst       []byte
	err       error
}

func (t *stagedTransfer) finish(success bool) error {
	t.once.Do(func() {
		if success && t.dst != nil {
			copy(t.dst, t.pinned)
		}
		t.err = t.api.freePinned(t.ctx, t.pinned)
		t.pinned = nil
		t.dst = nil
		t.completed.Store(true)
	})
	return t.err
}

// finishAfterContext is only called when the context was successfully
// destroyed after a failed stream/context synchronization.
func (t *stagedTransfer) finishAfterContext() error {
	t.once.Do(func() {
		t.err = t.api.freePinnedAfterContext(t.pinned)
		t.pinned = nil
		t.dst = nil
		t.completed.Store(true)
	})
	return t.err
}
func finishTransfers(ts []*stagedTransfer, success bool) error {
	var errs []error
	for _, t := range ts {
		if err := t.finish(success); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}
func (s *nativeStream) pruneTransfers() {
	keep := s.staged[:0]
	for _, t := range s.staged {
		if !t.completed.Load() {
			keep = append(keep, t)
		}
	}
	clear(s.staged[len(keep):])
	s.staged = keep
}
func (s *nativeStream) Upload(raw memory.Buffer, offset int, src []byte) error {
	return s.transfer(raw, offset, src, true)
}
func (s *nativeStream) Download(raw memory.Buffer, offset int, dst []byte) error {
	return s.transfer(raw, offset, dst, false)
}
func (s *nativeStream) transfer(raw memory.Buffer, offset int, data []byte, upload bool) error {
	b, ok := raw.(*buffer)
	if !ok || b.dev != s.dev {
		return memory.ErrInvalidBuffer
	}
	if err := memory.CheckRange(b.size, offset, len(data)); err != nil {
		return err
	}
	d := s.dev
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || b.closed {
		return memory.ErrClosed
	}
	if len(data) == 0 {
		return nil
	}
	api, ok := d.api.(transferDriver)
	if !ok {
		return backend.ErrUnsupportedCapability
	}
	s.pruneTransfers()
	pinned, err := api.allocPinned(d.handle, len(data))
	if err != nil {
		return err
	}
	t := &stagedTransfer{api: api, ctx: d.handle, pinned: pinned}
	if upload {
		copy(pinned, data)
	} else {
		t.dst = data
	}
	// Retain staging even if the driver reports an asynchronous launch error;
	// stream shutdown is responsible for draining before cleanup.
	s.staged = append(s.staged, t)
	if err := api.copyAsync(d.handle, s.handle, b.ptr+uint64(offset), pinned, upload); err != nil {
		t.dst = nil // do not publish an unsuccessful download
		return err
	}
	return nil
}

var _ stream.TransferStream = (*nativeStream)(nil)
