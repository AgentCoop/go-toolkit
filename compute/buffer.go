package compute

import (
	"context"
	"errors"
	"fmt"

	"go-toolkit/compute/backend"
	"go-toolkit/compute/memory"
)

// Buffer is an owned allocation bound to one exact opened device. It is not
// copied, and its capacity is immutable. Views borrow it without extending
// its lifetime; Close or runtime shutdown invalidates execution through them.
type Buffer struct {
	self   *Buffer
	device *Device
	native memory.Buffer
	size   int
}

// Allocate uses the optional memory capability under a runtime execution
// lease. The device cleans up any surviving allocations when closed.
func (e *Execution) Allocate(ctx context.Context, size int) (*Buffer, error) {
	if err := memory.CheckRange(size, 0, 0); err != nil {
		return nil, err
	}
	var b *Buffer
	err := e.Run(ctx, func(ctx context.Context, k KernelContext) error {
		a, ok := k.Device().(memory.Allocator)
		if !ok {
			return backend.ErrUnsupportedCapability
		}
		native, err := a.Allocate(ctx, size)
		if err != nil {
			return err
		}
		if isNil(native) {
			return memory.ErrInvalidBuffer
		}
		if native.Size() != size || native.IsClosed() {
			return errors.Join(fmt.Errorf("%w: allocation size or state mismatch", memory.ErrInvalidBuffer), native.Close())
		}
		b = &Buffer{device: e.device, native: native, size: size}
		b.self = b
		return nil
	})
	return b, err
}

func (b *Buffer) initialized() bool { return b != nil && b.self == b && b.device != nil }
func (b *Buffer) Size() int {
	if !b.initialized() {
		return 0
	}
	return b.size
}
func (b *Buffer) Device() *Device {
	if !b.initialized() {
		return nil
	}
	return b.device
}

// Validate checks runtime liveness and allocation state; it is not a lease.
func (b *Buffer) Validate() error {
	if !b.initialized() {
		return memory.ErrInvalidBuffer
	}
	if err := b.device.Validate(); err != nil {
		return err
	}
	if b.native.IsClosed() {
		return memory.ErrClosed
	}
	return nil
}

// Close releases this allocation early; the backend synchronizes with
// concurrent native work and runtime shutdown.
func (b *Buffer) Close() error {
	if !b.initialized() {
		return memory.ErrInvalidBuffer
	}
	return b.native.Close()
}

// Read copies bytes from the device into dst using a runtime lease.
func (b *Buffer) Read(ctx context.Context, offset int, dst []byte) error {
	if !b.initialized() {
		return memory.ErrInvalidBuffer
	}
	if err := memory.CheckRange(b.size, offset, len(dst)); err != nil {
		return err
	}
	return (&Execution{device: b.device}).Run(ctx, func(ctx context.Context, k KernelContext) error {
		return b.native.Read(ctx, offset, dst)
	})
}

// Write copies bytes from src onto the device using a runtime lease.
func (b *Buffer) Write(ctx context.Context, offset int, src []byte) error {
	if !b.initialized() {
		return memory.ErrInvalidBuffer
	}
	if err := memory.CheckRange(b.size, offset, len(src)); err != nil {
		return err
	}
	return (&Execution{device: b.device}).Run(ctx, func(ctx context.Context, k KernelContext) error {
		return b.native.Write(ctx, offset, src)
	})
}

// Buffer borrows provider storage for a synchronous trusted kernel. The
// native implementation must recheck its state under its own work lock;
// callers may close it concurrently. Never retain the returned handle.
func (k KernelContext) Buffer(b *Buffer) (memory.Buffer, error) {
	if !b.initialized() {
		return nil, memory.ErrInvalidBuffer
	}
	if k.device == nil || k.device != b.device {
		return nil, ErrForeignDevice
	}
	if b.native.IsClosed() {
		return nil, memory.ErrClosed
	}
	return b.native, nil
}
