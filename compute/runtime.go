// Package compute provides device ownership and synchronous/asynchronous execution of
// typed numerical kernels. It does not import concrete device providers.
package compute

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"sync"

	"go-toolkit/compute/backend"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/lang/funcopt"
)

var (
	// ErrClosed means the runtime is closing, closed or uninitialized.
	ErrClosed = errors.New("compute: runtime closed")

	// ErrForeignDevice means the device is not an owned handle of this runtime.
	ErrForeignDevice = errors.New("compute: device not owned by runtime")

	// ErrInvalidProvider means a provider or its returned metadata/handle
	// violates the backend contract.
	ErrInvalidProvider = errors.New("compute: invalid backend provider")

	// ErrDuplicateProvider means two providers declare the same name.
	ErrDuplicateProvider = errors.New("compute: duplicate backend provider")

	// ErrInvalidOption means a runtime option is invalid.
	ErrInvalidOption = errors.New("compute: invalid option")

	// ErrInvalidContext means a nil context was supplied.
	ErrInvalidContext = errors.New("compute: nil context")
)

// Options configures a Runtime. Use typed functional options to supply
// providers explicitly; there is no implicit default backend.
type Options struct {
	providers []backend.Provider
	kernels   []backend.KernelProvider
}

// WithBackend adds a device provider to the runtime configuration.
func (Options) WithBackend(p backend.Provider) funcopt.Option[Options] {
	return func(o *Options) {
		o.providers = append(o.providers, p)
	}
}

// WithKernels adds an explicit numerical kernel provider. Registration hooks
// run in option order during New, before the dispatcher becomes immutable.
func (Options) WithKernels(p backend.KernelProvider) funcopt.Option[Options] {
	return func(o *Options) {
		o.kernels = append(o.kernels, p)
	}
}

type providerEntry struct {
	name string
	kind device.Kind
	p    backend.Provider
}

// Runtime owns the provider registry and every successfully opened device.
// Its methods are safe for concurrent use. The zero value is not initialized;
// construct a Runtime using New. A Runtime must not be copied after creation.
type Runtime struct {
	mu        sync.Mutex
	closing   bool
	active    sync.WaitGroup
	closeDone chan struct{}
	closeErr  error

	dispatcher *dispatch.Registry
	providers  map[string]providerEntry
	ordered    []providerEntry
	owned      map[*Device]struct{}
	opened     []*Device
	streams    map[*Stream]struct{}
	events     map[*streamEvent]struct{}
}

// New creates a runtime and validates its configuration, registers typed kernels and freezes
// the dispatcher. It does not discover
// or open devices. Providers are reusable; the runtime owns opened handles,
// not the configuration objects themselves.
func New(ctx context.Context, opts ...funcopt.Option[Options]) (*Runtime, error) {
	if err := contextErr(ctx); err != nil {
		return nil, err
	}
	var config Options
	for _, opt := range opts {
		if opt == nil {
			return nil, ErrInvalidOption
		}
	}
	funcopt.Apply(&config, opts...)

	r := &Runtime{
		closeDone:  make(chan struct{}),
		dispatcher: dispatch.New(),
		providers:  make(map[string]providerEntry, len(config.providers)),
		ordered:    make([]providerEntry, 0, len(config.providers)),
		owned:      make(map[*Device]struct{}),
		streams:    make(map[*Stream]struct{}),
		events:     make(map[*streamEvent]struct{}),
	}
	for _, p := range config.providers {
		if isNil(p) {
			return nil, fmt.Errorf("%w: nil provider", ErrInvalidProvider)
		}
		entry := providerEntry{name: p.Name(), kind: p.Kind(), p: p}
		id := device.ID{Kind: entry.kind, Driver: entry.name}
		if err := id.Validate(); err != nil {
			return nil, fmt.Errorf("%w: %w", ErrInvalidProvider, err)
		}
		if _, exists := r.providers[entry.name]; exists {
			return nil, fmt.Errorf("%w: %q", ErrDuplicateProvider, entry.name)
		}
		r.providers[entry.name] = entry
		r.ordered = append(r.ordered, entry)
	}
	for _, p := range config.kernels {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if isNil(p) {
			return nil, fmt.Errorf("%w: nil kernel provider", ErrInvalidProvider)
		}
		if r.dispatcher.IsFrozen() {
			return nil, fmt.Errorf("%w: kernel provider froze registry", ErrInvalidProvider)
		}
		if err := p.RegisterKernels(r.dispatcher); err != nil {
			return nil, fmt.Errorf("compute: register kernels: %w", err)
		}
		if r.dispatcher.IsFrozen() {
			return nil, fmt.Errorf("%w: kernel provider froze registry", ErrInvalidProvider)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := r.dispatcher.Freeze(); err != nil {
		return nil, err
	}
	return r, nil
}

// Dispatcher returns the immutable kernel registry owned by this runtime.
// It remains safe to inspect/resolve after Close; executing a kernel still
// requires a live execution context. A nil or zero runtime returns nil.
func (r *Runtime) Dispatcher() *dispatch.Registry {
	if r == nil {
		return nil
	}
	return r.dispatcher
}

// Devices discovers fresh device metadata. Results are detached snapshots,
// sorted by driver and ordinal. Failure of any provider is returned rather
// than silently hiding it or returning a partial inventory.
func (r *Runtime) Devices(ctx context.Context) ([]device.Info, error) {
	if err := r.begin(ctx); err != nil {
		return nil, err
	}
	defer r.active.Done()
	var result []device.Info
	for _, entry := range r.ordered {
		infos, err := discoverProvider(ctx, entry)
		if err != nil {
			return nil, err
		}
		result = append(result, infos...)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	sortDevices(result)
	return result, nil
}

// DiscoveryReport distinguishes available devices from provider failures.
// Unlike Devices, Discover reports successful inventories even when an
// independent provider is unavailable. It never silently selects a device.
type DiscoveryReport struct {
	Devices  []device.Info
	Failures []DiscoveryFailure
}
type DiscoveryFailure struct {
	Driver string
	Err    error
}

func (r *Runtime) Discover(ctx context.Context) (DiscoveryReport, error) {
	if err := r.begin(ctx); err != nil {
		return DiscoveryReport{}, err
	}
	defer r.active.Done()
	var report DiscoveryReport
	for _, entry := range r.ordered {
		if err := ctx.Err(); err != nil {
			return report, err
		}
		infos, err := discoverProvider(ctx, entry)
		if err != nil {
			report.Failures = append(report.Failures, DiscoveryFailure{entry.name, err})
			continue
		}
		report.Devices = append(report.Devices, infos...)
	}
	sortDevices(report.Devices)
	return report, ctx.Err()
}
func discoverProvider(ctx context.Context, entry providerEntry) ([]device.Info, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	infos, err := entry.p.Discover(ctx)
	if err != nil {
		return nil, fmt.Errorf("compute: discover %q: %w", entry.name, err)
	}
	seen := make(map[device.ID]struct{}, len(infos))
	result := make([]device.Info, 0, len(infos))
	for _, info := range infos {
		if err := info.ID.Validate(); err != nil {
			return nil, fmt.Errorf("%w: %q discovery: %w", ErrInvalidProvider, entry.name, err)
		}
		if !entry.matches(info.ID) {
			return nil, fmt.Errorf("%w: %q discovered foreign ID %s", ErrInvalidProvider, entry.name, info.ID)
		}
		if _, ok := seen[info.ID]; ok {
			return nil, fmt.Errorf("%w: %q discovered duplicate ID %s", ErrInvalidProvider, entry.name, info.ID)
		}
		seen[info.ID] = struct{}{}
		result = append(result, info.Clone())
	}
	return result, nil
}
func sortDevices(result []device.Info) {
	slices.SortFunc(result, func(a, b device.Info) int {
		if c := cmp.Compare(a.ID.Driver, b.ID.Driver); c != 0 {
			return c
		}
		return cmp.Compare(a.ID.Ordinal, b.ID.Ordinal)
	})
}

// Open opens a device and transfers its ownership to the runtime. Each
// successful call creates a distinct runtime-local handle, even for the same
// ID. Handles may be closed individually; Runtime.Close releases surviving
// handles in reverse order of successful publication. If shutdown begins during Open, any resulting
// handle is cleaned up and ErrClosed is returned.
func (r *Runtime) Open(ctx context.Context, id device.ID) (*Device, error) {
	if err := id.Validate(); err != nil {
		return nil, err
	}
	if err := r.begin(ctx); err != nil {
		return nil, err
	}
	defer r.active.Done()

	entry, exists := r.providers[id.Driver]
	if !exists || !entry.matches(id) {
		return nil, fmt.Errorf("%w: %s", backend.ErrDeviceNotFound, id)
	}
	handle, err := entry.p.Open(ctx, id)
	if err != nil {
		return nil, closeRejected(handle, fmt.Errorf("compute: open %s: %w", id, err))
	}
	if isNil(handle) {
		return nil, fmt.Errorf("%w: %q returned a nil device", ErrInvalidProvider, entry.name)
	}
	info := handle.Info()
	if info.ID != id {
		return nil, closeRejected(handle, fmt.Errorf("%w: opened %s, expected %s", ErrInvalidProvider, info.ID, id))
	}

	d := &Device{runtime: r, handle: handle, info: info.Clone(), closeDone: make(chan struct{}), active: &sync.WaitGroup{}}
	d.self = d
	r.mu.Lock()
	if r.closing {
		r.mu.Unlock()
		return nil, closeRejected(handle, ErrClosed)
	}
	r.owned[d] = struct{}{}
	r.opened = append(r.opened, d)
	r.mu.Unlock()
	return d, nil
}

// Execution binds synchronous execution to an owned device. It does not
// allocate a queue, start a goroutine or reopen the provider handle.
func (r *Runtime) Execution(d *Device) (*Execution, error) {
	return r.ExecutionWithOptions(d, ExecutionOptions{})
}

// ExecutionWithOptions binds an immutable dispatch policy to an owned device.
func (r *Runtime) ExecutionWithOptions(d *Device, options ExecutionOptions) (*Execution, error) {
	if r == nil || r.closeDone == nil {
		return nil, ErrClosed
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closing {
		return nil, ErrClosed
	}
	if d == nil || d.self != d || d.runtime != r {
		return nil, ErrForeignDevice
	}
	if d.closing {
		return nil, ErrClosed
	}
	if _, exists := r.owned[d]; !exists {
		return nil, ErrForeignDevice
	}
	return &Execution{device: d, options: options}, nil
}

// IsClosed reports whether the runtime no longer accepts new work. It returns
// true both while shutdown is draining and after it has completed.
func (r *Runtime) IsClosed() bool {
	if r == nil || r.closeDone == nil {
		return true
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.closing
}

// Close rejects new work, waits for all admitted discovery/open/execution
// calls, drains streams, releases events, and closes all owned devices. It attempts every close even after
// errors. Concurrent and repeated calls wait for and return the same result.
//
// Close intentionally has no deadline: it cannot release a handle still in
// use. Do not call Close from a callback or provider call admitted by this
// runtime, since that would wait for itself.
func (r *Runtime) Close() error {
	if r == nil || r.closeDone == nil {
		return nil
	}
	r.mu.Lock()
	if r.closing {
		r.mu.Unlock()
		<-r.closeDone
		return r.closeErr
	}
	r.closing = true
	r.mu.Unlock()

	// begin serializes positive Add calls against setting closing.
	r.active.Wait()

	var errs []error
	// Device.Close arbitrates early release and drains its owned streams/events.
	r.mu.Lock()
	opened := slices.Clone(r.opened)
	r.mu.Unlock()
	for i := len(opened) - 1; i >= 0; i-- {
		if err := opened[i].Close(); err != nil {
			errs = append(errs, err)
		}
	}
	r.closeErr = errors.Join(errs...)
	r.opened = nil
	r.owned = nil
	r.ordered = nil
	r.providers = nil
	close(r.closeDone)
	return r.closeErr
}

// begin acquires a runtime lease. Callers must defer active.Done on success.
// Never call provider or kernel code while holding mu.
func (r *Runtime) begin(ctx context.Context) error {
	if err := contextErr(ctx); err != nil {
		return err
	}
	if r == nil || r.closeDone == nil {
		return ErrClosed
	}
	r.mu.Lock()
	if r.closing {
		r.mu.Unlock()
		return ErrClosed
	}
	r.active.Add(1)
	r.mu.Unlock()
	if err := ctx.Err(); err != nil {
		r.active.Done()
		return err
	}
	return nil
}

func (e providerEntry) matches(id device.ID) bool {
	return id.Driver == e.name && id.Kind == e.kind
}

func contextErr(ctx context.Context) error {
	if ctx == nil {
		return ErrInvalidContext
	}
	return ctx.Err()
}

// Detect typed nils in provider interfaces at registration/open time. This
// is not used by the per-operation execution path.
func isNil(v any) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		return rv.IsNil()
	default:
		return false
	}
}

func closeRejected(handle backend.Device, cause error) error {
	if !isNil(handle) {
		if err := handle.Close(); err != nil {
			return errors.Join(cause, fmt.Errorf("compute: close rejected device: %w", err))
		}
	}
	return cause
}
