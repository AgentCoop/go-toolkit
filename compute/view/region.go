package view

import (
	"runtime"
	"unsafe"

	"go-toolkit/compute"
)

// Region is an immutable, type-erased conservative footprint of borrowed storage.
// It keeps the backing host allocation reachable, but does not extend the
// lifetime of an explicitly closed device buffer.
type Region struct {
	dev    *compute.Device
	buffer *compute.Buffer
	host   unsafe.Pointer // live interior pointer, never a stored uintptr
	offset uintptr
	size   uintptr
}

// Valid reports structural initialization, not device or buffer liveness.
func (r Region) Valid() bool { return r.dev != nil }

// Empty reports an initialized region that accesses no memory.
func (r Region) Empty() bool { return r.Valid() && r.size == 0 }

// Device returns the exact opened device associated with this footprint.
func (r Region) Device() *compute.Device { return r.dev }

// ValidateFor checks liveness and exact device identity.
func (r Region) ValidateFor(e *compute.Execution) error {
	if err := validateFor(r.dev, e); err != nil {
		return err
	}
	if r.buffer != nil {
		return r.buffer.Validate()
	}
	return nil
}

// Overlaps conservatively detects byte overlap. Strided regions include
// holes in their enclosing interval; invalid regions are conservatively unknown.
func (r Region) Overlaps(other Region) bool {
	if !r.Valid() || !other.Valid() {
		return true
	}
	if r.size == 0 || other.size == 0 {
		return false
	}
	if r.buffer != nil || other.buffer != nil {
		if r.buffer == nil || r.buffer != other.buffer {
			return false
		}
		return intervalsOverlap(r.offset, r.size, other.offset, other.size)
	}
	result := intervalsOverlap(uintptr(r.host), r.size, uintptr(other.host), other.size)
	runtime.KeepAlive(r)
	runtime.KeepAlive(other)
	return result
}

// Difference-based interval comparison avoids address-end overflow.
func intervalsOverlap(a, an, b, bn uintptr) bool {
	if a <= b {
		return b-a < an
	}
	return a-b < bn
}

func hostRegion[T any](dev *compute.Device, data []T) Region {
	r := Region{dev: dev}
	if dev != nil && len(data) != 0 {
		r.host = unsafe.Pointer(&data[0])
		r.size = uintptr(len(data)) * unsafe.Sizeof(data[0])
	}
	return r
}

// NewBufferRegion borrows a byte interval of a live device buffer.
func NewBufferRegion(b *compute.Buffer, offset, size int) (Region, error) {
	if b == nil {
		return Region{}, ErrInvalidView
	}
	if err := b.Validate(); err != nil {
		return Region{}, err
	}
	if offset < 0 || size < 0 || offset > b.Size() || size > b.Size()-offset {
		return Region{}, ErrBounds
	}
	return Region{dev: b.Device(), buffer: b, offset: uintptr(offset), size: uintptr(size)}, nil
}

// Region returns the physical byte interval covering the logical dense view.
// The promoted method is available on Dense, Vector and Matrix.
func (v denseView[T]) Region() Region {
	if !v.Valid() {
		return Region{}
	}
	if v.buffer != nil {
		r := Region{dev: v.dev, buffer: v.buffer}
		if v.count != 0 {
			size := uintptr(DTypeOf[T]().Size())
			r.offset = uintptr(v.lo) * size
			r.size = uintptr(v.hi-v.lo+1) * size
		}
		return r
	}
	if v.count == 0 {
		return Region{dev: v.dev}
	}
	return hostRegion(v.dev, v.data[v.lo:v.hi+1])
}

// Region returns the scalar's one-element footprint.
func (s ScalarView[T]) Region() Region { return s.v.Region() }

// Regions returns values, row indices and column indices in that order.
func (v COO[T, I]) Regions() []Region {
	return []Region{hostRegion(v.dev, v.values), hostRegion(v.dev, v.rows), hostRegion(v.dev, v.cols)}
}

// Regions returns values, offsets and indices in that order. Both CSR and CSC
// expose this method; structural arrays must remain read-only.
func (v compressedView[T, I]) Regions() []Region {
	return []Region{hostRegion(v.dev, v.values), hostRegion(v.dev, v.offsets), hostRegion(v.dev, v.indices)}
}
