// Package memory defines provider-side synchronous device storage contracts.
// Runtime-facing ownership and execution leases are handled by compute.
package memory

import (
	"context"
	"errors"
)

var (
	ErrClosed        = errors.New("compute/memory: buffer closed")
	ErrBounds        = errors.New("compute/memory: buffer bounds")
	ErrInvalidBuffer = errors.New("compute/memory: invalid buffer")
)

// Allocator is an optional capability of an opened backend.Device.
// The device owns all successful allocations and must release any remaining
// buffers on device close. A zero-byte allocation is valid.
type Allocator interface {
	Allocate(ctx context.Context, size int) (Buffer, error)
}

// Buffer is provider-owned byte storage. Methods must be concurrency-safe;
// Close is idempotent and safe to race with device close. Implementations must
// prevent use-after-free when transfers or kernels race with Close.
// Read and Write are synchronous; host slices must not be retained.
type Buffer interface {
	Size() int
	IsClosed() bool
	Read(ctx context.Context, offset int, dst []byte) error
	Write(ctx context.Context, offset int, src []byte) error
	Close() error
}

// CheckRange validates an interval without integer overflow.
func CheckRange(size, offset, length int) error {
	if size < 0 || offset < 0 || length < 0 || offset > size || length > size-offset {
		return ErrBounds
	}
	return nil
}

// Stats reports managed public-buffer and pinned staging bytes. Backend
// private workspaces and driver allocations are excluded.
type Stats struct {
	DeviceInUse, DeviceCached int64
	PinnedInUse, PinnedCached int64
}

// Manager is an optional cache inspection and trimming capability.
type Manager interface {
	MemoryStats() Stats
	TrimMemory() error
}
