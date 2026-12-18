package compute

import (
	"go-toolkit/compute/backend"
	"go-toolkit/compute/device"
)

// Device is the runtime-owned identity of an opened backend handle. It is
// immutable to callers and should be used by pointer, not copied. Handles
// with equal IDs can still represent different opens or different runtimes.
// Individual handles cannot be closed directly in the synchronous API;
// their owning Runtime releases them at shutdown.
type Device struct {
	runtime *Runtime
	handle  backend.Device
	info    device.Info
}

// ID returns the runtime-local provider/device address. It is safe to call
// after the runtime has closed.
func (d *Device) ID() device.ID {
	return d.info.ID
}

// Info returns a detached snapshot captured at open time. It remains valid
// after runtime shutdown and does not expose native handles.
func (d *Device) Info() device.Info {
	return d.info.Clone()
}

// Validate checks that this exact handle is owned by a live runtime. A copied,
// zero or nil Device is not an owned handle. It does not acquire an execution
// lease; Run still checks admission when work begins.
func (d *Device) Validate() error {
	if d == nil || d.runtime == nil {
		return ErrForeignDevice
	}
	r := d.runtime
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closing {
		return ErrClosed
	}
	if _, ok := r.owned[d]; !ok {
		return ErrForeignDevice
	}
	return nil
}
