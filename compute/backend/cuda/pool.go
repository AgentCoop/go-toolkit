package cuda

import (
	"errors"
	"fmt"
	"sync"

	"go-toolkit/compute/memory"
)

// MemoryOptions bounds reusable caches and outstanding staging per stream.
// Zero cache limits disable caching. Pending limits must be positive;
// a single transfer larger than the byte limit is allowed in an empty queue.
type MemoryOptions struct {
	DeviceCacheBytes        int
	PinnedCacheBytes        int
	MaxPendingTransferBytes int
	MaxPendingTransfers     int
}

func DefaultMemoryOptions() MemoryOptions {
	return MemoryOptions{64 << 20, 32 << 20, 64 << 20, 1024}
}

func (o MemoryOptions) validate() error {
	if o.DeviceCacheBytes < 0 || o.PinnedCacheBytes < 0 || o.MaxPendingTransferBytes <= 0 || o.MaxPendingTransfers <= 0 {
		return fmt.Errorf("cuda: invalid memory options")
	}
	return nil
}

// Device cache is protected by Device.mu. Exact-sized blocks preserve the
// existing allocation ABI. Reuse requires completed prior native work.
type deviceCache struct {
	limit, bytes, live int
	blocks             map[int][]uint64
}

func (d *Device) allocBufferLocked(size int) (uint64, error) {
	p := &d.cache
	if blocks := p.blocks[size]; len(blocks) > 0 {
		ptr := blocks[len(blocks)-1]
		p.blocks[size] = blocks[:len(blocks)-1]
		if len(blocks) == 1 {
			delete(p.blocks, size)
		}
		p.bytes -= size
		p.live += size
		return ptr, nil
	}
	ptr, err := d.api.alloc(d.handle, size)
	if err != nil && p.bytes > 0 {
		// Release cached storage under pressure, then try the allocation once.
		var de *DriverError
		if errors.As(err, &de) && de.Code == 2 {
			if trimErr := d.trimDeviceLocked(); trimErr != nil {
				return 0, errors.Join(err, trimErr)
			}
			ptr, err = d.api.alloc(d.handle, size)
		}
	}
	if err == nil {
		p.live += size
	}
	return ptr, err
}

func (d *Device) retireBufferLocked(ptr uint64, size int) error {
	p := &d.cache
	p.live -= size
	if size <= p.limit-p.bytes {
		if api, ok := d.api.(streamDriver); ok {
			// A buffer can have been used by arbitrary streams. This is the
			// conservative safe retirement boundary, not a launch boundary.
			if err := api.syncContext(d.handle); err != nil {
				return err
			}
			if p.blocks == nil {
				p.blocks = make(map[int][]uint64)
			}
			p.blocks[size] = append(p.blocks[size], ptr)
			p.bytes += size
			return nil
		}
	}
	return d.api.free(d.handle, ptr)
}

func (d *Device) trimDeviceLocked() error {
	var errs []error
	for size, blocks := range d.cache.blocks {
		keep := blocks[:0]
		for _, ptr := range blocks {
			if err := d.api.free(d.handle, ptr); err != nil {
				errs = append(errs, err)
				keep = append(keep, ptr)
			} else {
				d.cache.bytes -= size
			}
		}
		if len(keep) == 0 {
			delete(d.cache.blocks, size)
		} else {
			d.cache.blocks[size] = keep
		}
	}
	return errors.Join(errs...)
}

// Pinned allocations are recycled by any event observer, independently of
// the opened device's work mutex. No DMA may reference a cached block.
type pinnedCache struct {
	mu                 sync.Mutex
	limit, bytes, live int
	blocks             map[int][][]byte
}

func (p *pinnedCache) acquire(api transferDriver, ctx uintptr, size int) ([]byte, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if blocks := p.blocks[size]; len(blocks) > 0 {
		b := blocks[len(blocks)-1]
		blocks[len(blocks)-1] = nil
		p.blocks[size] = blocks[:len(blocks)-1]
		if len(blocks) == 1 {
			delete(p.blocks, size)
		}
		p.bytes -= size
		p.live += size
		return b, nil
	}
	b, err := api.allocPinned(ctx, size)
	if err == nil {
		p.live += size
	}
	return b, err
}
func (p *pinnedCache) release(api transferDriver, ctx uintptr, b []byte) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.live -= len(b)
	if len(b) <= p.limit-p.bytes {
		if p.blocks == nil {
			p.blocks = make(map[int][][]byte)
		}
		p.blocks[len(b)] = append(p.blocks[len(b)], b)
		p.bytes += len(b)
		return nil
	}
	return api.freePinned(ctx, b)
}
func (p *pinnedCache) trim(api transferDriver, ctx uintptr) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	var errs []error
	for size, blocks := range p.blocks {
		keep := blocks[:0]
		for _, b := range blocks {
			if err := api.freePinned(ctx, b); err != nil {
				errs = append(errs, err)
				keep = append(keep, b)
			} else {
				p.bytes -= size
			}
		}
		clear(blocks[len(keep):])
		if len(keep) == 0 {
			delete(p.blocks, size)
		} else {
			p.blocks[size] = keep
		}
	}
	return errors.Join(errs...)
}

func (d *Device) MemoryStats() memory.Stats {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.pinned.mu.Lock()
	defer d.pinned.mu.Unlock()
	return memory.Stats{DeviceInUse: int64(d.cache.live), DeviceCached: int64(d.cache.bytes),
		PinnedInUse: int64(d.pinned.live), PinnedCached: int64(d.pinned.bytes)}
}
func (d *Device) TrimMemory() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return memory.ErrClosed
	}
	err := d.trimDeviceLocked()
	if api, ok := d.api.(transferDriver); ok {
		err = errors.Join(err, d.pinned.trim(api, d.handle))
	}
	return err
}

var _ memory.Manager = (*Device)(nil)
