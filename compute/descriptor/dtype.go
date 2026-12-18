// Package descriptor defines numerical data metadata independently of storage,
// devices, numerical kernels and dispatch.
package descriptor

import (
	"errors"
	"fmt"
)

// DType identifies the scalar representation of an operand, not its Go type.
type DType uint8

const (
	Float32 DType = iota + 1
	Float64
	Complex64
	Complex128
	Int8
	Int16
	Int32
	Int64
	Uint8
	Uint16
	Uint32
	Uint64
	Bool
)

// ErrInvalidDType reports an unknown or zero scalar type.
var ErrInvalidDType = errors.New("compute/descriptor: invalid dtype")

// Size returns the size in bytes of one scalar, or zero for an unknown type.
// Bool is represented as one byte; complex types contain two real components.
func (d DType) Size() int {
	switch d {
	case Int8, Uint8, Bool:
		return 1
	case Int16, Uint16:
		return 2
	case Float32, Int32, Uint32:
		return 4
	case Float64, Complex64, Int64, Uint64:
		return 8
	case Complex128:
		return 16
	default:
		return 0
	}
}

// Valid reports whether the scalar type is recognized.
func (d DType) Valid() bool { return d.Size() != 0 }

// IsFloat reports whether d is a real floating-point type.
func (d DType) IsFloat() bool { return d == Float32 || d == Float64 }

// IsComplex reports whether d is a complex floating-point type.
func (d DType) IsComplex() bool { return d == Complex64 || d == Complex128 }

// IsInteger reports whether d is a signed or unsigned integer type.
func (d DType) IsInteger() bool { return d >= Int8 && d <= Uint64 }

// IsBool reports whether d represents Boolean values.
func (d DType) IsBool() bool { return d == Bool }

// String returns the scalar type's diagnostic name.
func (d DType) String() string {
	switch d {
	case Float32:
		return "float32"
	case Float64:
		return "float64"
	case Complex64:
		return "complex64"
	case Complex128:
		return "complex128"
	case Int8:
		return "int8"
	case Int16:
		return "int16"
	case Int32:
		return "int32"
	case Int64:
		return "int64"
	case Uint8:
		return "uint8"
	case Uint16:
		return "uint16"
	case Uint32:
		return "uint32"
	case Uint64:
		return "uint64"
	case Bool:
		return "bool"
	default:
		return fmt.Sprintf("dtype(%d)", uint8(d))
	}
}
