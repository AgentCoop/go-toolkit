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
	pool      *pinnedCache
	size      int
	pinned    []byte
	dst       []byte
	publish   func([]byte) error
	err       error
}

func (t *stagedTransfer) finish(success bool) error {
	t.once.Do(func() {
		if success && t.dst != nil {
			copy(t.dst, t.pinned)
		}
		if success && t.publish != nil {
			t.err = t.publish(t.pinned)
		}
		if success && t.pool != nil {
			t.err = errors.Join(t.err, t.pool.release(t.api, t.ctx, t.pinned))
		} else {
			t.err = errors.Join(t.err, t.api.freePinned(t.ctx, t.pinned))
			if t.pool != nil {
				t.pool.mu.Lock()
				t.pool.live -= t.size
				t.pool.mu.Unlock()
			}
		}
		t.pinned = nil
		t.dst = nil
		t.publish = nil
		t.completed.Store(true)
	})
	return t.err
}

// finishAfterContext is only called when the context was successfully
// destroyed after a failed stream/context synchronization.
func (t *stagedTransfer) finishAfterContext() error {
	t.once.Do(func() {
		t.err = t.api.freePinnedAfterContext(t.pinned)
		if t.pool != nil {
			t.pool.mu.Lock()
			t.pool.live -= t.size
			t.pool.mu.Unlock()
		}
		t.pinned = nil
		t.dst = nil
		t.publish = nil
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
	s.pendingBytes = 0
	for _, t := range s.staged {
		if !t.completed.Load() {
			keep = append(keep, t)
			s.pendingBytes += t.size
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
	// Bound both the number and aggregate size of outstanding staging.
	// Drain only at the high-water mark, before allocating more pinned bytes.
	s.pruneTransfers()
	limits := d.memoryOptions
	if len(s.staged) > 0 && (len(s.staged) >= limits.MaxPendingTransfers || len(data) > limits.MaxPendingTransferBytes-s.pendingBytes) {
		if err := s.Synchronize(); err != nil {
			return err
		}
	}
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
	pinned, err := d.pinned.acquire(api, d.handle, len(data))
	if err != nil {
		return err
	}
	t := &stagedTransfer{api: api, ctx: d.handle, pinned: pinned, pool: &d.pinned, size: len(data)}
	if upload {
		copy(pinned, data)
	} else {
		t.dst = data
	}
	// Retain staging even if the driver reports an asynchronous launch error;
	// stream shutdown is responsible for draining before cleanup.
	s.staged = append(s.staged, t)
	s.pendingBytes += t.size
	if err := api.copyAsync(d.handle, s.handle, b.ptr+uint64(offset), pinned, upload); err != nil {
		t.dst = nil // do not publish an unsuccessful download
		return err
	}
	return nil
}

var _ stream.TransferStream = (*nativeStream)(nil)
