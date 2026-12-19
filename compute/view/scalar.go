package view

import (
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
)

// ScalarView is a one-element borrowed view. Vector exposes the existing
// vector-operand ABI, allowing scalar arithmetic and reductions on one device.
type ScalarView[T Scalar] struct{ v Vector[T] }

// AsScalar validates that the vector contains exactly one logical element.
func (v Vector[T]) AsScalar() (ScalarView[T], error) {
	if !v.Valid() {
		return ScalarView[T]{}, ErrInvalidView
	}
	if v.Len() != 1 {
		return ScalarView[T]{}, ErrRank
	}
	return ScalarView[T]{v: v}, nil
}

// NewScalar borrows one host element.
func NewScalar[T Scalar](dev *compute.Device, data []T) (ScalarView[T], error) {
	v, err := NewVector(dev, data)
	if err != nil {
		return ScalarView[T]{}, err
	}
	return v.AsScalar()
}

// NewBufferScalar borrows the first element of a device allocation.
func NewBufferScalar[T Scalar](b *compute.Buffer) (ScalarView[T], error) {
	v, err := NewBufferVector[T](b, 1)
	if err != nil {
		return ScalarView[T]{}, err
	}
	return v.AsScalar()
}
func (s ScalarView[T]) Vector() Vector[T]       { return s.v }
func (s ScalarView[T]) Device() *compute.Device { return s.v.Device() }
func (s ScalarView[T]) At() T                   { return s.v.At(0) }
func (s ScalarView[T]) Set(v T)                 { s.v.Set(0, v) }

// Valid reports structural initialization.
func (s ScalarView[T]) Valid() bool                       { return s.v.Valid() && s.v.Len() == 1 }
func (s ScalarView[T]) Descriptor() descriptor.Descriptor { return s.v.Descriptor() }
func (s ScalarView[T]) ValidateFor(e *compute.Execution) error {
	if !s.Valid() {
		return ErrInvalidView
	}
	return s.v.ValidateFor(e)
}
