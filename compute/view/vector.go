package view

import (
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
)

// Vector is a typed rank-one strided view. The zero value is invalid.
type Vector[T Scalar] struct{ denseView[T] }

// NewVector borrows an entire Go slice as a contiguous CPU vector.
func NewVector[T Scalar](dev *compute.Device, data []T) (Vector[T], error) {
	return NewStridedVector(dev, data, 0, len(data), 1)
}

// NewStridedVector borrows length elements with a signed element stride.
func NewStridedVector[T Scalar](dev *compute.Device, data []T, offset, length, stride int) (Vector[T], error) {
	d, err := NewStrided(dev, data, offset, descriptor.Shape{length}, []int{stride})
	if err != nil {
		return Vector[T]{}, err
	}
	return d.AsVector()
}

// Len returns the logical vector length (zero for an invalid view).
func (v Vector[T]) Len() int { return v.count }

// Stride returns the element stride, or zero for an invalid view.
func (v Vector[T]) Stride() int {
	if !v.Valid() {
		return 0
	}
	return v.desc.Strides[0]
}

// At returns a host element; device-backed views panic with ErrHostAccess.
// An invalid index panics with ErrIndex.
func (v Vector[T]) At(i int) T {
	if i < 0 || i >= v.count {
		panic(ErrIndex)
	}
	return v.hostData()[v.offset+i*v.desc.Strides[0]]
}

// Set writes a host element; device-backed views panic with ErrHostAccess.
// An invalid index panics with ErrIndex.
func (v Vector[T]) Set(i int, value T) {
	if i < 0 || i >= v.count {
		panic(ErrIndex)
	}
	v.hostData()[v.offset+i*v.desc.Strides[0]] = value
}

// Slice selects [start,end) with unit logical step.
func (v Vector[T]) Slice(start, end int) (Vector[T], error) { return v.SliceStep(start, end, 1) }

// SliceStep selects [start,end) with a positive logical step.
func (v Vector[T]) SliceStep(start, end, step int) (Vector[T], error) {
	d, err := v.Dense().Slice(0, start, end, step)
	if err != nil {
		return Vector[T]{}, err
	}
	return d.AsVector()
}

// Reverse returns a view with reversed logical order.
func (v Vector[T]) Reverse() (Vector[T], error) {
	d, err := v.Dense().Reverse(0)
	if err != nil {
		return Vector[T]{}, err
	}
	return d.AsVector()
}

// AsColumnMatrix presents a vector as an n-by-1 matrix without copying,
// including when its stride is negative or non-unit.
func (v Vector[T]) AsColumnMatrix() (Matrix[T], error) {
	if !v.Valid() {
		return Matrix[T]{}, ErrInvalidView
	}
	d, err := descriptor.NewStrided(DTypeOf[T](), descriptor.Shape{v.Len(), 1}, []int{v.Stride(), 1})
	if err != nil {
		return Matrix[T]{}, err
	}
	h, err := v.rebind(v.Offset(), d)
	return Matrix[T]{h}, err
}
