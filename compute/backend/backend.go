// Package backend defines the provider-side contracts consumed by the compute
// runtime. It does not import concrete drivers, the runtime or numerical ops.
package backend

import (
	"context"
	"errors"

	"go-toolkit/compute/device"
)

var (
	// ErrUnavailable means the provider cannot currently operate (for example,
	// a required native driver is absent). A functioning provider with no
	// visible devices returns an empty discovery result, not this error.
	ErrUnavailable = errors.New("compute/backend: provider unavailable")

	// ErrDeviceNotFound means a syntactically valid device ID does not belong
	// to the provider or is no longer visible.
	ErrDeviceNotFound = errors.New("compute/backend: device not found")

	// ErrUnsupportedCapability means a requested optional device capability
	// is not implemented or is not supported on that device.
	ErrUnsupportedCapability = errors.New("compute/backend: unsupported capability")

	// ErrClosed means an operation requires a device that has been closed.
	ErrClosed = errors.New("compute/backend: device closed")
)

// Provider discovers and opens devices for exactly one device kind. Provider
// instances are reusable configuration/discovery objects; all resources owned
// by an opened device must be released through Device.Close. Providers must be
// safe for concurrent calls and must not require a thread-local current device.
// Implementations may probe or initialize native driver infrastructure inside
// Discover or Open, but constructing a provider should not open a device.
//
// Kernel registration is intentionally a separate contract: multiple numerical
// kernel providers may target devices opened by the same device provider.
type Provider interface {
	// Name returns the stable identifier used as device.ID.Driver. It is
	// unique among registered providers in a runtime and must satisfy the
	// same identifier syntax as ID.Driver.
	Name() string

	// Kind returns the stable device family managed by the provider.
	Kind() device.Kind

	// Discover returns detached metadata for currently visible devices.
	// Every ID must match Name and Kind and have a unique nonnegative ordinal.
	// Discovery may be repeated; it does not transfer ownership of any handle.
	Discover(ctx context.Context) ([]device.Info, error)

	// Open returns a new owned handle for a device, or an error. The provider
	// must validate the ID, verify provider membership and current availability,
	// and release partially acquired resources on failure. A successful handle
	// must have an Info().ID exactly equal to id. Invalid IDs wrap
	// device.ErrInvalidID; unknown IDs wrap ErrDeviceNotFound.
	//
	// ctx bounds initialization. It does not determine the lifetime of a
	// successfully returned handle. Each successful Open creates a separate
	// ownership obligation, even if native resources are internally shared.
	Open(ctx context.Context, id device.ID) (Device, error)
}

// Device is an opened provider-side handle, owned by the compute runtime.
// It is distinct from a device.ID or a user-facing runtime device
// handle. The runtime can discover optional capabilities through additional
// narrow interfaces. Devices need not implement allocation, asynchronous
// queues or numerical operators directly.
//
// The runtime must prevent new work and drain in-flight work before closing
// the handle. Kernel implementations borrow it and must not close it.
type Device interface {
	// Info returns a detached metadata snapshot for this handle. Its ID is
	// stable through the handle's lifetime; Info remains safe after Close.
	Info() device.Info

	// Close releases the resources owned by this handle. Calls must be
	// idempotent and safe to make concurrently. A failed Close still leaves
	// the handle logically closed; the error reports a cleanup failure.
	// Close must not race with device work; the owning runtime coordinates it.
	Close() error
}
