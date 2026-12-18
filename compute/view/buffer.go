package view

import (
	"fmt"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
)

// FromBuffer binds a strided descriptor and a typed logical origin to an
// owned device allocation. Views do not own the allocation. CPU native
// buffers are not yet supported; CPU kernels consume borrowed Go slices.
func FromBuffer[T Scalar](b *compute.Buffer, offset int, d descriptor.Descriptor) (Dense[T], error) {
	if err := b.Validate(); err != nil {
		return Dense[T]{}, err
	}
	if b.Device().ID().Kind == device.KindCPU {
		return Dense[T]{}, ErrUnsupportedStorage
	}
	if b.Size()%DTypeOf[T]().Size() != 0 {
		return Dense[T]{}, fmt.Errorf("%w: buffer is not an integral scalar array", ErrBounds)
	}
	h, err := bindStorage[T](b.Device(), nil, b, offset, d.Clone())
	return Dense[T]{h}, err
}

// NewBufferVector creates a contiguous vector over the beginning of b.
func NewBufferVector[T Scalar](b *compute.Buffer, length int) (Vector[T], error) {
	d, err := descriptor.NewContiguous(DTypeOf[T](), descriptor.Shape{length})
	if err != nil {
		return Vector[T]{}, err
	}
	v, err := FromBuffer[T](b, 0, d)
	if err != nil {
		return Vector[T]{}, err
	}
	return v.AsVector()
}

// NewBufferMatrix creates a contiguous row-major matrix over a device buffer.
func NewBufferMatrix[T Scalar](b *compute.Buffer, rows, cols int) (Matrix[T], error) {
	d, err := descriptor.NewContiguous(DTypeOf[T](), descriptor.Shape{rows, cols})
	if err != nil {
		return Matrix[T]{}, err
	}
	v, err := FromBuffer[T](b, 0, d)
	if err != nil {
		return Matrix[T]{}, err
	}
	return v.AsMatrix()
}
