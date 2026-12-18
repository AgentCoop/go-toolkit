package view

import (
	"fmt"
	"slices"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
)

// denseView is shared by Dense, Vector and Matrix. Its descriptor is private
// and immutable; the borrowed host or device storage may be mutated.
type denseView[T Scalar] struct {
	dev    *compute.Device
	data   []T
	buffer *compute.Buffer
	desc   descriptor.Descriptor
	offset int
	count  int
	lo, hi int // Inclusive storage interval; hi is -1 for an empty view.
}

// Dense is an arbitrary-rank strided array view. Its zero value is invalid.
type Dense[T Scalar] struct{ denseView[T] }

// NewDense creates a C-order dense view starting at storage element zero.
func NewDense[T Scalar](dev *compute.Device, data []T, shape descriptor.Shape) (Dense[T], error) {
	d, err := descriptor.NewContiguous(DTypeOf[T](), shape)
	if err != nil {
		return Dense[T]{}, err
	}
	return bindNewHost(dev, data, 0, d)
}

// NewStrided creates a dense view with signed element strides and a logical
// origin at offset. The backing slice is borrowed, not copied.
func NewStrided[T Scalar](dev *compute.Device, data []T, offset int, shape descriptor.Shape, strides []int) (Dense[T], error) {
	d, err := descriptor.NewStrided(DTypeOf[T](), shape, strides)
	if err != nil {
		return Dense[T]{}, err
	}
	return bindNewHost(dev, data, offset, d)
}

// FromDescriptor binds a descriptor to a live CPU device and typed storage.
// Descriptor slices are copied, and every reachable element must fit in data.
func FromDescriptor[T Scalar](dev *compute.Device, data []T, offset int, d descriptor.Descriptor) (Dense[T], error) {
	return bindNewHost(dev, data, offset, d.Clone())
}

// bindNewHost accepts metadata whose slices have already been detached.
func bindNewHost[T Scalar](dev *compute.Device, data []T, offset int, d descriptor.Descriptor) (Dense[T], error) {
	if err := validateHostDevice(dev); err != nil {
		return Dense[T]{}, err
	}
	h, err := bindHost(dev, data, offset, d)
	return Dense[T]{h}, err
}

// bindHost binds an already validated CPU device.
// It takes ownership of already-detached descriptor metadata. Host memory
// remains accessible after runtime closure, but execution does not.
func bindHost[T Scalar](dev *compute.Device, data []T, offset int, d descriptor.Descriptor) (denseView[T], error) {
	return bindStorage(dev, data, nil, offset, d)
}

func bindStorage[T Scalar](dev *compute.Device, data []T, buffer *compute.Buffer, offset int, d descriptor.Descriptor) (denseView[T], error) {
	capacity := len(data)
	if buffer != nil {
		capacity = buffer.Size() / DTypeOf[T]().Size()
	}
	if d.Layout != descriptor.Strided {
		return denseView[T]{}, descriptor.ErrNotStrided
	}
	if d.DType != DTypeOf[T]() {
		return denseView[T]{}, fmt.Errorf("%w: descriptor %s, storage %s", ErrTypeMismatch, d.DType, DTypeOf[T]())
	}
	b, err := d.ElementBounds()
	if err != nil {
		return denseView[T]{}, err
	}
	n, err := d.Shape.NumElements()
	if err != nil {
		return denseView[T]{}, err
	}
	if offset < 0 || offset > capacity {
		return denseView[T]{}, ErrBounds
	}
	h := denseView[T]{dev: dev, data: data[:len(data):len(data)], buffer: buffer, desc: d, offset: offset, count: n, hi: -1}
	if !b.Empty {
		// Check without adding offset to untrusted relative bounds first.
		if b.Min < -offset || b.Max >= capacity-offset {
			return denseView[T]{}, fmt.Errorf("%w: relative [%d,%d], origin %d, storage length %d", ErrBounds, b.Min, b.Max, offset, capacity)
		}
		h.lo, h.hi = offset+b.Min, offset+b.Max
	}
	return h, nil
}

// Valid reports structural initialization, not whether the runtime is live.
func (v denseView[T]) Valid() bool { return v.dev != nil }

// Device returns the exact runtime-owned device handle.
func (v denseView[T]) Device() *compute.Device { return v.dev }

// Descriptor returns detached metadata, safe for passing to dispatch.
func (v denseView[T]) Descriptor() descriptor.Descriptor { return v.desc.Clone() }

// NumElements returns the logical element count.
func (v denseView[T]) NumElements() int { return v.count }

// Offset returns the logical origin index in the backing storage.
func (v denseView[T]) Offset() int { return v.offset }

// HostStorage returns the entire borrowed backing slice and logical origin.
// The slice may include elements outside the view; kernels must respect view
// bounds and strides. Its capacity is limited to its length. Panics with
// ErrHostAccess for native device storage.
func (v denseView[T]) HostStorage() ([]T, int) {
	if v.buffer != nil {
		panic(ErrHostAccess)
	}
	return v.data, v.offset
}

// Buffer returns the borrowed owned storage, or nil for a borrowed host slice.
func (v denseView[T]) Buffer() *compute.Buffer { return v.buffer }
func (v denseView[T]) hostData() []T {
	if v.buffer != nil {
		panic(ErrHostAccess)
	}
	return v.data
}
func (v denseView[T]) rebind(offset int, d descriptor.Descriptor) (denseView[T], error) {
	return bindStorage(v.dev, v.data, v.buffer, offset, d)
}

// ContiguousData returns just the logical, C-order data, or false for an
// invalid, non-contiguous, or device-backed view. The returned slice is mutable and borrowed.
func (v denseView[T]) ContiguousData() ([]T, bool) {
	if !v.Valid() || v.buffer != nil || !v.desc.IsContiguous() {
		return nil, false
	}
	end := v.offset + v.count
	return v.data[v.offset:end:end], true
}

// IsContiguous reports C-order contiguity.
func (v denseView[T]) IsContiguous() bool { return v.Valid() && v.desc.IsContiguous() }

// IsColumnMajor reports Fortran-order contiguity.
func (v denseView[T]) IsColumnMajor() bool { return v.Valid() && v.desc.IsColumnMajor() }

// ValidateFor checks exact device ownership and runtime liveness before Run.
// Calling it inside admitted work during shutdown is not needed.
func (v denseView[T]) ValidateFor(exec *compute.Execution) error {
	if v.dev == nil {
		return ErrInvalidView
	}
	if exec == nil || exec.Device() != v.dev {
		return ErrDeviceMismatch
	}
	if v.buffer != nil {
		return v.buffer.Validate()
	}
	return v.dev.Validate()
}

// Dense returns an arbitrary-rank view of the same storage and metadata.
func (v denseView[T]) Dense() Dense[T] { return Dense[T]{v} }

// Rank returns the number of logical axes.
func (v Dense[T]) Rank() int { return len(v.desc.Shape) }

// At returns an element; invalid rank or index panics with ErrIndex.
func (v Dense[T]) At(indices ...int) T { return v.hostData()[v.index(indices)] }

// Set writes an element; invalid rank or index panics with ErrIndex.
// Aliasing within a broadcast view affects all logical positions sharing it.
func (v Dense[T]) Set(value T, indices ...int) { v.hostData()[v.index(indices)] = value }

func (v Dense[T]) index(indices []int) int {
	if !v.Valid() || len(indices) != len(v.desc.Shape) {
		panic(ErrIndex)
	}
	pos := v.offset
	for i, n := range indices {
		if n < 0 || n >= v.desc.Shape[i] {
			panic(ErrIndex)
		}
		pos += n * v.desc.Strides[i]
	}
	return pos
}

// Slice selects [start,end) on one axis with a positive step. It never copies
// elements. An empty result retains a valid origin without indexing storage.
func (v Dense[T]) Slice(axis, start, end, step int) (Dense[T], error) {
	if !v.Valid() {
		return Dense[T]{}, ErrInvalidView
	}
	if axis < 0 || axis >= v.Rank() || start < 0 || end < start || end > v.desc.Shape[axis] || step <= 0 {
		return Dense[T]{}, ErrIndex
	}
	d := v.desc.Clone()
	length := 0
	if end > start {
		length = 1 + (end-start-1)/step
	}
	d.Shape[axis] = length
	offset := v.offset
	if v.count != 0 && length > 0 {
		offset += start * v.desc.Strides[axis]
	}
	// For at most one element (or an empty operand), the step is irrelevant
	// to reachable addresses; retaining the old stride avoids spurious overflow.
	if length > 1 && v.count != 0 {
		// The selected second element lies in the existing valid interval, so
		// this product is representable as an int.
		d.Strides[axis] *= step
	}
	h, err := v.rebind(offset, d)
	return Dense[T]{h}, err
}

// Reverse reverses a logical axis by changing origin and stride.
func (v Dense[T]) Reverse(axis int) (Dense[T], error) {
	if !v.Valid() {
		return Dense[T]{}, ErrInvalidView
	}
	if axis < 0 || axis >= v.Rank() {
		return Dense[T]{}, ErrIndex
	}
	if v.count == 0 || v.desc.Shape[axis] <= 1 {
		return v, nil
	}
	d := v.desc.Clone()
	offset := v.offset + (d.Shape[axis]-1)*d.Strides[axis]
	d.Strides[axis] = -d.Strides[axis]
	h, err := v.rebind(offset, d)
	return Dense[T]{h}, err
}

// Permute reorders all axes. axes must be a complete permutation of [0,rank).
func (v Dense[T]) Permute(axes ...int) (Dense[T], error) {
	if !v.Valid() {
		return Dense[T]{}, ErrInvalidView
	}
	if len(axes) != v.Rank() {
		return Dense[T]{}, ErrRank
	}
	d := v.desc.Clone()
	seen := make([]bool, len(axes))
	for i, a := range axes {
		if a < 0 || a >= len(axes) || seen[a] {
			return Dense[T]{}, ErrIndex
		}
		seen[a] = true
		d.Shape[i], d.Strides[i] = v.desc.Shape[a], v.desc.Strides[a]
	}
	h := v.denseView
	h.desc = d
	return Dense[T]{h}, nil
}

// Reshape changes the logical shape of a C-order contiguous view. Noncontiguous
// inputs require an explicit copy, which this borrowing API never performs.
func (v Dense[T]) Reshape(shape descriptor.Shape) (Dense[T], error) {
	if !v.Valid() {
		return Dense[T]{}, ErrInvalidView
	}
	if !v.IsContiguous() {
		return Dense[T]{}, ErrNotContiguous
	}
	d, err := descriptor.NewContiguous(v.desc.DType, shape)
	if err != nil {
		return Dense[T]{}, err
	}
	count, err := shape.NumElements()
	if err != nil {
		return Dense[T]{}, err
	}
	if count != v.count {
		return Dense[T]{}, descriptor.ErrInvalidShape
	}
	h, err := v.rebind(v.offset, d)
	return Dense[T]{h}, err
}

// AsVector converts a rank-one dense view without copying data or metadata.
func (v Dense[T]) AsVector() (Vector[T], error) {
	if !v.Valid() {
		return Vector[T]{}, ErrInvalidView
	}
	if v.Rank() != 1 {
		return Vector[T]{}, ErrRank
	}
	return Vector[T]{v.denseView}, nil
}

// AsMatrix converts a rank-two dense view without copying data or metadata.
func (v Dense[T]) AsMatrix() (Matrix[T], error) {
	if !v.Valid() {
		return Matrix[T]{}, ErrInvalidView
	}
	if v.Rank() != 2 {
		return Matrix[T]{}, ErrRank
	}
	return Matrix[T]{v.denseView}, nil
}

// Shape returns a detached logical shape.
func (v Dense[T]) Shape() descriptor.Shape { return v.desc.Shape.Clone() }

// Strides returns detached element strides.
func (v Dense[T]) Strides() []int { return slices.Clone(v.desc.Strides) }
