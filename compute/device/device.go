// Package device describes compute devices independently of their providers.
package device

import (
	"errors"
	"fmt"
	"slices"
)

// Kind identifies a device family. Providers may define additional kinds.
type Kind string

const (
	KindCPU  Kind = "cpu"
	KindCUDA Kind = "cuda"
	KindROCm Kind = "rocm"
)

// ErrInvalidID indicates a malformed device identifier.
var ErrInvalidID = errors.New("compute/device: invalid ID")

// ID identifies a device within a single compute runtime. Driver identifies
// the registered backend provider, not a particular numerical kernel.
// An ordinal is provider-local; the ID is not a permanent hardware identity.
type ID struct {
	Kind    Kind
	Driver  string
	Ordinal int
}

// Validate checks identifier syntax, not whether the device exists or belongs
// to a particular runtime. The kind and driver must be lowercase ASCII tokens
// beginning with a letter or digit and may contain '.', '_' or '-'.
func (id ID) Validate() error {
	switch {
	case !validIdentifier(string(id.Kind)):
		return fmt.Errorf("%w: invalid kind %q", ErrInvalidID, id.Kind)
	case !validIdentifier(id.Driver):
		return fmt.Errorf("%w: invalid driver %q", ErrInvalidID, id.Driver)
	case id.Ordinal < 0:
		return fmt.Errorf("%w: negative ordinal %d", ErrInvalidID, id.Ordinal)
	default:
		return nil
	}
}

// String returns a diagnostic representation, not a persistent device address.
func (id ID) String() string {
	return fmt.Sprintf("%s/%s:%d", id.Kind, id.Driver, id.Ordinal)
}

func validIdentifier(s string) bool {
	if len(s) == 0 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') {
			continue
		}
		if i > 0 && (c == '.' || c == '_' || c == '-') {
			continue
		}
		return false
	}
	return true
}

// Feature is an extensible, namespaced boolean capability, such as "cpu.avx2".
// Feature availability must reflect what a provider can actually use.
type Feature string

// Info is a snapshot of provider-supplied device metadata. CapacityBytes is
// the total accessible memory capacity, or zero when unknown; it is not the
// currently available allocation budget. Features are not required to be sorted.
type Info struct {
	ID            ID
	Name          string
	Vendor        string
	CapacityBytes uint64
	Features      []Feature
}

// HasFeature reports whether the snapshot advertises a feature.
func (i Info) HasFeature(feature Feature) bool {
	return slices.Contains(i.Features, feature)
}

// Clone returns a detached snapshot, including its feature slice.
func (i Info) Clone() Info {
	i.Features = slices.Clone(i.Features)
	return i
}
