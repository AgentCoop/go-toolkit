package dispatch

import (
	"errors"
	"fmt"

	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
)

var (
	// ErrInvalidKey reports malformed dispatch indexing metadata.
	ErrInvalidKey = errors.New("compute/dispatch: invalid key")
	// ErrInvalidRequest reports invalid or inconsistent operand/device metadata.
	ErrInvalidRequest = errors.New("compute/dispatch: invalid request")
)

// Key is the coarse candidate index for a specific operation. Additional
// operand metadata and device features are checked during resolution.
type Key struct {
	Device device.Kind
	DType  descriptor.DType
	Layout descriptor.Layout
}

// Validate checks key syntax and supported descriptor enums.
func (k Key) Validate() error {
	if err := (device.ID{Kind: k.Device, Driver: "dispatch"}).Validate(); err != nil {
		return fmt.Errorf("%w: %w", ErrInvalidKey, err)
	}
	if !k.DType.Valid() || !k.Layout.Valid() {
		return fmt.Errorf("%w: dtype %s, layout %s", ErrInvalidKey, k.DType, k.Layout)
	}
	return nil
}

// Request contains read-only metadata used in candidate selection. Primary
// chooses the operand whose dtype/layout index the table. The operator must
// already validate actual operand residency, ownership, shapes, aliasing and
// mutation rules; metadata alone cannot verify those semantics.
type Request struct {
	Device        device.Info
	Operands      []descriptor.Descriptor
	Primary       int
	Deterministic bool
}

// Key validates all operand descriptors and device identity, and derives the
// coarse index from the primary operand. No mutable storage is inspected.
func (q Request) Key() (Key, error) {
	if err := q.Device.ID.Validate(); err != nil {
		return Key{}, fmt.Errorf("%w: %w", ErrInvalidRequest, err)
	}
	if q.Primary < 0 || q.Primary >= len(q.Operands) {
		return Key{}, fmt.Errorf("%w: primary operand %d of %d", ErrInvalidRequest, q.Primary, len(q.Operands))
	}
	for i, op := range q.Operands {
		if err := op.Validate(); err != nil {
			return Key{}, fmt.Errorf("%w: operand %d: %w", ErrInvalidRequest, i, err)
		}
	}
	p := q.Operands[q.Primary]
	return Key{Device: q.Device.ID.Kind, DType: p.DType, Layout: p.Layout}, nil
}
