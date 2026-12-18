// Package view binds numerical metadata to borrowed host slices or owned
// device buffers. Views own neither the storage nor the compute device.
// Sparse views remain host-only. Borrowed host storage must stay valid and
// unmodified by conflicting work until asynchronous operations complete.
package view

import (
	"errors"
	"fmt"
	"reflect"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
)

// Scalar is a Go scalar with a supported descriptor representation. Named
// types are accepted; int and uint map to their platform-dependent bit width.
type Scalar interface {
	~float32 | ~float64 | ~complex64 | ~complex128 |
		~int | ~int8 | ~int16 | ~int32 | ~int64 |
		~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~bool
}

// Index is an integer type suitable for host sparse structural indices.
type Index interface {
	~int | ~int32 | ~int64 | ~uint | ~uint32 | ~uint64
}

var (
	ErrUnsupportedStorage = errors.New("compute/view: native CPU buffers are not supported")
	ErrHostAccess         = errors.New("compute/view: device storage is not host accessible")
	ErrInvalidView        = errors.New("compute/view: invalid view")
	ErrUnsupportedDevice  = errors.New("compute/view: host storage requires a CPU device")
	ErrDeviceMismatch     = errors.New("compute/view: execution device mismatch")
	ErrTypeMismatch       = errors.New("compute/view: scalar type mismatch")
	ErrBounds             = errors.New("compute/view: storage bounds")
	ErrIndex              = errors.New("compute/view: logical index out of bounds")
	ErrRank               = errors.New("compute/view: unexpected rank")
	ErrNotContiguous      = errors.New("compute/view: not C-order contiguous")
	ErrInvalidStructure   = errors.New("compute/view: invalid sparse structure")
)

// DTypeOf returns the scalar representation of T, including named Go types.
func DTypeOf[T Scalar]() descriptor.DType {
	t := reflect.TypeFor[T]()
	switch t.Kind() {
	case reflect.Float32:
		return descriptor.Float32
	case reflect.Float64:
		return descriptor.Float64
	case reflect.Complex64:
		return descriptor.Complex64
	case reflect.Complex128:
		return descriptor.Complex128
	case reflect.Int8:
		return descriptor.Int8
	case reflect.Int16:
		return descriptor.Int16
	case reflect.Int32:
		return descriptor.Int32
	case reflect.Int64:
		return descriptor.Int64
	case reflect.Uint8:
		return descriptor.Uint8
	case reflect.Uint16:
		return descriptor.Uint16
	case reflect.Uint32:
		return descriptor.Uint32
	case reflect.Uint64:
		return descriptor.Uint64
	case reflect.Int:
		if t.Size() == 4 {
			return descriptor.Int32
		}
		return descriptor.Int64
	case reflect.Uint:
		if t.Size() == 4 {
			return descriptor.Uint32
		}
		return descriptor.Uint64
	case reflect.Bool:
		return descriptor.Bool
	default:
		panic("compute/view: unsupported scalar constraint")
	}
}

func validateHostDevice(dev *compute.Device) error {
	if dev == nil {
		return ErrDeviceMismatch
	}
	if err := dev.Validate(); err != nil {
		return err
	}
	if dev.ID().Kind != device.KindCPU {
		return fmt.Errorf("%w: %s", ErrUnsupportedDevice, dev.ID())
	}
	return nil
}

// validateFor checks exact opened-handle identity, not merely a matching ID.
func validateFor(dev *compute.Device, exec *compute.Execution) error {
	if dev == nil {
		return ErrInvalidView
	}
	if exec == nil || exec.Device() != dev {
		return ErrDeviceMismatch
	}
	return dev.Validate()
}
