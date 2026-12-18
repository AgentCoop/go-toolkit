package compute

import (
	"context"
	"errors"

	"go-toolkit/compute/backend"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/stream"
)

var (
	// ErrInvalidExecution means an execution context was not created by a runtime.
	ErrInvalidExecution = errors.New("compute: invalid execution")

	// ErrNilKernel means no executable callback was supplied.
	ErrNilKernel = errors.New("compute: nil kernel")
)

// Execution is an immutable binding to an opened device. It is inexpensive
// to reuse. Independent calls may run concurrently, including on the same
// device; kernels and callers are responsible for any operation-specific
// synchronization, native thread affinity and shared operand safety.
type Execution struct {
	device  *Device
	options ExecutionOptions
}

// ExecutionOptions controls kernel selection. Deterministic requests exclude
// candidates that do not declare deterministic execution.
type ExecutionOptions struct{ Deterministic bool }

// Options returns the immutable kernel selection policy.
func (e *Execution) Options() ExecutionOptions {
	if e == nil {
		return ExecutionOptions{}
	}
	return e.options
}

// Device returns the runtime-owned device identity, not its native handle.
func (e *Execution) Device() *Device {
	return e.device
}

// Dispatcher returns this execution's immutable runtime-owned kernel registry.
func (e *Execution) Dispatcher() *dispatch.Registry {
	if e == nil || e.device == nil {
		return nil
	}
	return e.device.runtime.Dispatcher()
}

// KernelContext is a call-scoped borrowed token passed only to trusted
// kernel code. It is valid for the duration of its Run or Submit callback. Do not retain
// it or close its provider handle. Only stream-aware callbacks may enqueue
// native work that outlives the callback, into the borrowed NativeStream.
type KernelContext struct {
	device *Device
	stream stream.Stream
}

// NativeStream returns the borrowed native queue, or nil for synchronous
// execution and ordered software streams. Only stream-aware kernels may
// submit asynchronous native work.
func (k KernelContext) NativeStream() stream.Stream { return k.stream }

// Device returns the borrowed provider-side handle. This is a trusted-kernel
// API, not an ownership transfer. Accessing it outside Run is unsupported.
func (k KernelContext) Device() backend.Device {
	return k.device.handle
}

// Info returns detached device metadata without giving access to native state.
func (k KernelContext) Info() device.Info {
	return k.device.Info()
}

// Run executes fn inline on the calling goroutine, holding a runtime lease
// until it returns or panics. It neither schedules a goroutine nor serializes
// independent calls. The callback must complete all work before returning;
// asynchronous submission is not supported by this API.
//
// Cancellation is cooperative: an already cancelled context prevents entry,
// and a running callback is responsible for observing cancellation. Its result
// is returned unchanged (including successful completion concurrent with
// cancellation). A panic propagates to the caller but still releases the lease.
// The callback must not call its runtime's Close or retain KernelContext.
func (e *Execution) Run(ctx context.Context, fn func(context.Context, KernelContext) error) error {
	if e == nil || e.device == nil || e.device.runtime == nil {
		return ErrInvalidExecution
	}
	if fn == nil {
		return ErrNilKernel
	}
	if err := e.device.begin(ctx); err != nil {
		return err
	}
	defer e.device.end()
	return fn(ctx, KernelContext{device: e.device})
}
