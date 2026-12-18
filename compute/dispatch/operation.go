// Package dispatch registers and selects typed numerical kernels. It does not
// execute kernels, allocate data, perform transfers, or import compute.Runtime.
package dispatch

import (
	"errors"
	"fmt"
	"reflect"
)

var (
	// ErrInvalidOperation reports a zero or malformed operation token.
	ErrInvalidOperation = errors.New("compute/dispatch: invalid operation")
	// ErrOperationConflict reports distinct tokens declaring the same name.
	ErrOperationConflict = errors.New("compute/dispatch: operation name conflict")
)

// Operation is a copyable, strongly typed token for a kernel function
// signature. Independent definitions of the same name are distinct tokens;
// a registry accepts only one of them. Its zero value is invalid.
type Operation[F any] struct {
	_  [0]*F // Preserve the signature in the underlying type (no cross-F conversions).
	id *operationID
}

type operationID struct {
	name string
}

// Define creates an operation token without global registration. It is meant
// for package-level declarations and panics on an invalid name or non-function
// type parameter. Names are lowercase ASCII identifiers (dots, underscores,
// and hyphens are permitted after the first character).
func Define[F any](name string) Operation[F] {
	if !validIdentifier(name) || reflect.TypeFor[F]().Kind() != reflect.Func {
		panic(fmt.Errorf("%w: %q, type %v", ErrInvalidOperation, name, reflect.TypeFor[F]()))
	}
	return Operation[F]{id: &operationID{name: name}}
}

// Name returns the stable operation name, or the empty string for a zero token.
func (op Operation[F]) Name() string {
	if op.id == nil {
		return ""
	}
	return op.id.name
}

func validIdentifier(s string) bool {
	if len(s) == 0 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 'a' && c <= 'z' || c >= '0' && c <= '9' {
			continue
		}
		if i > 0 && (c == '.' || c == '_' || c == '-') {
			continue
		}
		return false
	}
	return true
}
