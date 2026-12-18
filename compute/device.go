package compute

import (
	"context"
	"errors"
	"fmt"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/device"
	"slices"
	"sync"
)

// Device is the runtime-owned identity of an opened backend handle. It is
// immutable to callers and should be used by pointer, not copied. Handles
// with equal IDs can still represent different opens or different runtimes.
// Close releases the handle and drains its streams; Runtime.Close also
// releases any remaining handles.
type Device struct {
	self      *Device
	runtime   *Runtime
	handle    backend.Device
	info      device.Info
	closing   bool // Protected by runtime.mu.
	active    *sync.WaitGroup
	closeDone chan struct{}
	closeErr  error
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
	if d == nil || d.self != d || d.runtime == nil {
		return ErrForeignDevice
	}
	r := d.runtime
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closing || d.closing {
		return ErrClosed
	}
	if _, ok := r.owned[d]; !ok {
		return ErrForeignDevice
	}
	return nil
}

// begin leases both the runtime and this opened device against shutdown.
func (d *Device) begin(ctx context.Context) error {
	if err := contextErr(ctx); err != nil {
		return err
	}
	if d == nil || d.self != d || d.runtime == nil {
		return ErrForeignDevice
	}
	r := d.runtime
	r.mu.Lock()
	if r.closing || d.closing {
		r.mu.Unlock()
		return ErrClosed
	}
	if _, ok := r.owned[d]; !ok {
		r.mu.Unlock()
		return ErrForeignDevice
	}
	r.active.Add(1)
	d.active.Add(1)
	r.mu.Unlock()
	if err := ctx.Err(); err != nil {
		d.end()
		return err
	}
	return nil
}
func (d *Device) end() { d.active.Done(); d.runtime.active.Done() }

// Close rejects new device work, drains accepted calls and streams, releases
// events and closes the backend. Concurrent calls return the same result.
// Do not call Close from a callback running under this device's lease.
func (d *Device) Close() error {
	if d == nil || d.self != d || d.runtime == nil || d.closeDone == nil {
		return ErrForeignDevice
	}
	r := d.runtime
	r.mu.Lock()
	if d.closing {
		r.mu.Unlock()
		<-d.closeDone
		return d.closeErr
	}
	if _, ok := r.owned[d]; !ok {
		r.mu.Unlock()
		return ErrForeignDevice
	}
	d.closing = true
	r.mu.Unlock()
	d.active.Wait()
	r.mu.Lock()
	var streams []*Stream
	var events []*streamEvent
	for s := range r.streams {
		if s.Device() == d {
			streams = append(streams, s)
		}
	}
	for e := range r.events {
		if e.device == d {
			events = append(events, e)
		}
	}
	r.mu.Unlock()
	var errs []error
	for _, s := range streams {
		if err := s.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	for _, e := range events {
		if err := e.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if err := d.handle.Close(); err != nil {
		errs = append(errs, fmt.Errorf("compute: close %s: %w", d.info.ID, err))
	}
	d.handle = nil
	d.closeErr = errors.Join(errs...)
	r.mu.Lock()
	delete(r.owned, d)
	r.opened = slices.DeleteFunc(r.opened, func(other *Device) bool { return other == d })
	r.mu.Unlock()
	close(d.closeDone)
	return d.closeErr
}
