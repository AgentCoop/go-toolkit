// Package vulkancuda implements Linux opaque-FD external memory and binary
// semaphore import into an existing CUDA context. It does not import WebGPU
// objects: the producer must explicitly allocate exportable Vulkan resources,
// transfer queue-family ownership and export the corresponding descriptors.
package vulkancuda

import (
	"errors"
	"sync"
)

var ErrUnavailable = errors.New("Vulkan/CUDA interop requires linux, cgo, and cuda build tag")
var ErrInvalid = errors.New("Vulkan/CUDA interop: invalid argument or closed resource")

// Buffer owns a CUDA import and its mapped device range. The caller retains
// ownership of the original fd and must keep the producer allocation and
// CUDA context alive until Close. Pointer must not be used after Close.
type Buffer struct {
	mu      sync.Mutex
	context uintptr
	memory  uintptr
	pointer uint64
	size    uint64
}

func (b *Buffer) Pointer() uint64 { b.mu.Lock(); defer b.mu.Unlock(); return b.pointer }
func (b *Buffer) Size() uint64    { return b.size }

// Semaphore imports an exportable Vulkan binary semaphore. Wait/Signal
// enqueue on the given CUDA stream (0 for default stream). The caller must
// pair signals and waits and ensure forward progress; Close synchronizes
// the context before destruction. Timeline semaphores are not supported.
type Semaphore struct {
	mu              sync.Mutex
	context, handle uintptr
}

func ImportBuffer(context uintptr, fd int, allocationSize, offset, size uint64, dedicated bool) (*Buffer, error) {
	if context == 0 || fd < 0 || allocationSize == 0 || size == 0 || offset > allocationSize || size > allocationSize-offset {
		return nil, ErrInvalid
	}
	return importBuffer(context, fd, allocationSize, offset, size, dedicated)
}
func ImportSemaphore(context uintptr, fd int) (*Semaphore, error) {
	if context == 0 || fd < 0 {
		return nil, ErrInvalid
	}
	return importSemaphore(context, fd)
}
func (b *Buffer) Close() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.memory == 0 {
		return nil
	}
	if err := destroyBuffer(b); err != nil {
		return err
	}
	b.memory = 0
	b.pointer = 0
	return nil
}
func (s *Semaphore) Wait(stream uintptr) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == 0 {
		return ErrInvalid
	}
	return semaphoreOp(s, stream, false)
}
func (s *Semaphore) Signal(stream uintptr) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == 0 {
		return ErrInvalid
	}
	return semaphoreOp(s, stream, true)
}
func (s *Semaphore) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == 0 {
		return nil
	}
	if err := destroySemaphore(s); err != nil {
		return err
	}
	s.handle = 0
	return nil
}
