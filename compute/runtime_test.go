package compute_test

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
)

var ctx = context.Background()
var cpuID = device.ID{Kind: device.KindCPU, Driver: "go"}

type fakeProvider struct {
	name     string
	kind     device.Kind
	discover func(context.Context) ([]device.Info, error)
	open     func(context.Context, device.ID) (backend.Device, error)
}

func (p *fakeProvider) Name() string      { return p.name }
func (p *fakeProvider) Kind() device.Kind { return p.kind }
func (p *fakeProvider) id(ordinal int) device.ID {
	return device.ID{Kind: p.kind, Driver: p.name, Ordinal: ordinal}
}
func (p *fakeProvider) Discover(c context.Context) ([]device.Info, error) {
	if p.discover != nil {
		return p.discover(c)
	}
	return []device.Info{{ID: p.id(0)}}, nil
}
func (p *fakeProvider) Open(c context.Context, id device.ID) (backend.Device, error) {
	if p.open != nil {
		return p.open(c, id)
	}
	return &fakeDevice{info: device.Info{ID: id}}, nil
}

type fakeDevice struct {
	info      device.Info
	closeErr  error
	closeCall atomic.Int32
	onClose   func()
}

func (d *fakeDevice) Info() device.Info { return d.info.Clone() }
func (d *fakeDevice) Close() error {
	d.closeCall.Add(1)
	if d.onClose != nil {
		d.onClose()
	}
	return d.closeErr
}

func newRuntime(t testing.TB, p backend.Provider) *compute.Runtime {
	t.Helper()
	r, err := compute.New(ctx, compute.Options{}.WithBackend(p))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	return r
}

func openExecution(t testing.TB, r *compute.Runtime, id device.ID) (*compute.Device, *compute.Execution) {
	t.Helper()
	d, err := r.Open(ctx, id)
	if err != nil {
		t.Fatal(err)
	}
	e, err := r.Execution(d)
	if err != nil {
		t.Fatal(err)
	}
	return d, e
}

func expectError(t *testing.T, got, want error) {
	t.Helper()
	if !errors.Is(got, want) {
		t.Fatalf("error = %v, want %v", got, want)
	}
}

func receive[T any](t *testing.T, c <-chan T) T {
	t.Helper()
	select {
	case v := <-c:
		return v
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for operation")
		var zero T
		return zero
	}
}

func waitClosing(t *testing.T, r *compute.Runtime) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !r.IsClosed() {
		if time.Now().After(deadline) {
			t.Fatal("runtime did not begin shutdown")
		}
		runtime.Gosched()
	}
}

func releaseChannel(t *testing.T) (chan struct{}, func()) {
	t.Helper()
	c := make(chan struct{})
	var once sync.Once
	release := func() { once.Do(func() { close(c) }) }
	t.Cleanup(release)
	return c, release
}

func TestRuntimeCPU(t *testing.T) {
	r := newRuntime(t, cpu.New())
	infos, err := r.Devices(ctx)
	if err != nil || len(infos) != 1 || infos[0].ID != cpuID {
		t.Fatalf("Devices = %v, %v", infos, err)
	}
	d, e := openExecution(t, r, cpuID)
	if e.Device() != d || d.ID() != cpuID || d.Info().ID != cpuID {
		t.Fatal("execution is not bound to selected device")
	}
	c, cancel := context.WithCancel(ctx)
	defer cancel()
	values := []float64{1, 2, 3}
	if err := e.Run(c, func(got context.Context, call compute.KernelContext) error {
		if got != c || call.Info().ID != cpuID {
			t.Fatal("callback context or device changed")
		}
		native, ok := call.Device().(*cpu.Device)
		if !ok || native.IsClosed() {
			t.Fatal("expected live borrowed CPU device")
		}
		for i := range values {
			values[i] *= 2
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if values[2] != 6 {
		t.Fatalf("callback did not complete synchronously: %v", values)
	}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
	if !r.IsClosed() || d.Info().ID != cpuID {
		t.Fatal("closed runtime or detached metadata incorrect")
	}
	expectError(t, e.Run(ctx, func(context.Context, compute.KernelContext) error {
		t.Fatal("closed runtime executed callback")
		return nil
	}), compute.ErrClosed)
}

func TestRuntimeOptions(t *testing.T) {
	empty, err := compute.New(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer empty.Close()
	if infos, err := empty.Devices(ctx); len(infos) != 0 || err != nil {
		t.Fatalf("empty runtime discovery = %v, %v", infos, err)
	}
	if _, err := compute.New(nil); !errors.Is(err, compute.ErrInvalidContext) {
		t.Fatalf("nil context = %v", err)
	}
	if _, err := compute.New(ctx, nil); !errors.Is(err, compute.ErrInvalidOption) {
		t.Fatalf("nil option = %v", err)
	}
	var typedNil *fakeProvider
	for _, p := range []backend.Provider{nil, typedNil, &fakeProvider{name: "BAD", kind: device.KindCPU}, &fakeProvider{name: "bad"}} {
		_, err := compute.New(ctx, compute.Options{}.WithBackend(p))
		expectError(t, err, compute.ErrInvalidProvider)
	}
	_, err = compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithBackend(cpu.New()))
	expectError(t, err, compute.ErrDuplicateProvider)
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	_, err = compute.New(cancelled)
	expectError(t, err, context.Canceled)
}

func TestDiscoveryValidationAndOrdering(t *testing.T) {
	z := &fakeProvider{name: "z", kind: device.KindCPU}
	a := &fakeProvider{name: "a", kind: device.KindCUDA}
	original := []device.Info{{ID: z.id(3)}, {ID: z.id(0), Features: []device.Feature{"cpu.fma"}}}
	z.discover = func(context.Context) ([]device.Info, error) { return original, nil }
	r, err := compute.New(ctx, compute.Options{}.WithBackend(z), compute.Options{}.WithBackend(a))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	got, err := r.Devices(ctx)
	if err != nil || len(got) != 3 || got[0].ID != a.id(0) || got[1].ID != z.id(0) || got[2].ID != z.id(3) {
		t.Fatalf("discovery ordering = %v, %v", got, err)
	}
	got[1].Features[0] = "changed"
	if original[1].Features[0] != "cpu.fma" {
		t.Fatal("discovery exposes provider-owned feature storage")
	}

	cases := []struct {
		name  string
		infos []device.Info
	}{
		{"duplicate", []device.Info{{ID: z.id(0)}, {ID: z.id(0)}}},
		{"foreign", []device.Info{{ID: a.id(0)}}},
		{"invalid", []device.Info{{ID: device.ID{}}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := &fakeProvider{name: z.name, kind: z.kind, discover: func(context.Context) ([]device.Info, error) { return tc.infos, nil }}
			r := newRuntime(t, p)
			infos, err := r.Devices(ctx)
			expectError(t, err, compute.ErrInvalidProvider)
			if infos != nil {
				t.Fatalf("discovery returned partial invalid inventory: %v", infos)
			}
		})
	}
	unavailable := &fakeProvider{name: "x", kind: device.KindCUDA,
		discover: func(context.Context) ([]device.Info, error) { return nil, backend.ErrUnavailable }}
	r2, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithBackend(unavailable))
	if err != nil {
		t.Fatal(err)
	}
	defer r2.Close()
	infos, err := r2.Devices(ctx)
	expectError(t, err, backend.ErrUnavailable)
	if infos != nil {
		t.Fatal("failure returned partial inventory")
	}
}

func TestOpenValidationAndCleanup(t *testing.T) {
	p := &fakeProvider{name: "fake", kind: device.KindCPU}
	t.Run("bad ID", func(t *testing.T) {
		r := newRuntime(t, p)
		_, err := r.Open(ctx, device.ID{})
		expectError(t, err, device.ErrInvalidID)
		_, err = r.Open(ctx, cpuID)
		expectError(t, err, backend.ErrDeviceNotFound)
		_, err = r.Open(ctx, device.ID{Kind: device.KindCUDA, Driver: p.name})
		expectError(t, err, backend.ErrDeviceNotFound)
	})
	t.Run("nil handle", func(t *testing.T) {
		p := &fakeProvider{name: p.name, kind: p.kind, open: func(context.Context, device.ID) (backend.Device, error) {
			var d *fakeDevice
			return d, nil
		}}
		r := newRuntime(t, p)
		_, err := r.Open(ctx, p.id(0))
		expectError(t, err, compute.ErrInvalidProvider)
	})
	t.Run("mismatched handle", func(t *testing.T) {
		closeErr := errors.New("cleanup")
		d := &fakeDevice{info: device.Info{ID: p.id(1)}, closeErr: closeErr}
		p := &fakeProvider{name: p.name, kind: p.kind, open: func(context.Context, device.ID) (backend.Device, error) { return d, nil }}
		r := newRuntime(t, p)
		got, err := r.Open(ctx, p.id(0))
		expectError(t, err, compute.ErrInvalidProvider)
		expectError(t, err, closeErr)
		if got != nil || d.closeCall.Load() != 1 {
			t.Fatal("rejected handle not released")
		}
	})
	t.Run("error with nonnil handle", func(t *testing.T) {
		d := &fakeDevice{info: device.Info{ID: p.id(0)}}
		p := &fakeProvider{name: p.name, kind: p.kind, open: func(context.Context, device.ID) (backend.Device, error) { return d, backend.ErrUnavailable }}
		r := newRuntime(t, p)
		got, err := r.Open(ctx, p.id(0))
		expectError(t, err, backend.ErrUnavailable)
		if got != nil || d.closeCall.Load() != 1 {
			t.Fatal("provider error leaked returned handle")
		}
	})
}

func TestRuntimeHandleIsolation(t *testing.T) {
	p := cpu.New()
	r1, r2 := newRuntime(t, p), newRuntime(t, p)
	d1, e1 := openExecution(t, r1, cpuID)
	d2, e2 := openExecution(t, r2, cpuID)
	d3, _ := openExecution(t, r1, cpuID)
	if d1 == d2 || d1 == d3 || d1.ID() != d2.ID() {
		t.Fatal("device handle identity is not per-open and runtime-local")
	}
	_, err := r2.Execution(d1)
	expectError(t, err, compute.ErrForeignDevice)
	copied := *d1
	_, err = r1.Execution(&copied)
	expectError(t, err, compute.ErrForeignDevice)
	_, err = r1.Execution(nil)
	expectError(t, err, compute.ErrForeignDevice)

	if err := r1.Close(); err != nil {
		t.Fatal(err)
	}
	fn := func(context.Context, compute.KernelContext) error { return nil }
	expectError(t, e1.Run(ctx, fn), compute.ErrClosed)
	if err := e2.Run(ctx, fn); err != nil {
		t.Fatalf("closing first runtime affected second: %v", err)
	}
}

func TestShutdownDrainsRun(t *testing.T) {
	p := &fakeProvider{name: "fake", kind: device.KindCPU}
	native := &fakeDevice{info: device.Info{ID: p.id(0)}}
	p.open = func(context.Context, device.ID) (backend.Device, error) { return native, nil }
	r := newRuntime(t, p)
	d, e := openExecution(t, r, p.id(0))
	started := make(chan struct{})
	release, unblock := releaseChannel(t)
	runDone := make(chan error, 1)
	go func() {
		runDone <- e.Run(ctx, func(context.Context, compute.KernelContext) error {
			close(started)
			<-release
			if native.closeCall.Load() != 0 {
				return errors.New("device closed during kernel")
			}
			return nil
		})
	}()
	receive(t, started)
	closeDone := make(chan error, 1)
	go func() { closeDone <- r.Close() }()
	waitClosing(t, r)
	_, err := r.Devices(ctx)
	expectError(t, err, compute.ErrClosed)
	_, err = r.Open(ctx, p.id(0))
	expectError(t, err, compute.ErrClosed)
	_, err = r.Execution(d)
	expectError(t, err, compute.ErrClosed)
	expectError(t, e.Run(ctx, func(context.Context, compute.KernelContext) error {
		t.Fatal("new work admitted while shutting down")
		return nil
	}), compute.ErrClosed)
	select {
	case err := <-closeDone:
		t.Fatalf("shutdown finished early: %v", err)
	default:
	}
	if native.closeCall.Load() != 0 {
		t.Fatal("device released before admitted kernel completed")
	}
	unblock()
	if err := receive(t, runDone); err != nil {
		t.Fatal(err)
	}
	if err := receive(t, closeDone); err != nil {
		t.Fatal(err)
	}
	if native.closeCall.Load() != 1 {
		t.Fatal("device not closed exactly once")
	}
}

func TestShutdownDuringOpen(t *testing.T) {
	p := &fakeProvider{name: "fake", kind: device.KindCPU}
	native := &fakeDevice{info: device.Info{ID: p.id(0)}}
	started := make(chan struct{})
	r := newRuntime(t, p)
	release, unblock := releaseChannel(t)
	p.open = func(context.Context, device.ID) (backend.Device, error) {
		close(started)
		<-release
		return native, nil
	}
	opened := make(chan error, 1)
	go func() {
		d, err := r.Open(ctx, p.id(0))
		if d != nil {
			err = fmt.Errorf("unexpected published device: %v", d.ID())
		}
		opened <- err
	}()
	receive(t, started)
	done := make(chan error, 1)
	go func() { done <- r.Close() }()
	waitClosing(t, r)
	select {
	case err := <-done:
		t.Fatalf("shutdown finished before native Open returned: %v", err)
	default:
	}
	unblock()
	expectError(t, receive(t, opened), compute.ErrClosed)
	if err := receive(t, done); err != nil {
		t.Fatal(err)
	}
	if native.closeCall.Load() != 1 {
		t.Fatal("rejected native handle leaked or double-closed")
	}
}

func TestShutdownDrainsDiscovery(t *testing.T) {
	p := &fakeProvider{name: "fake", kind: device.KindCPU}
	r := newRuntime(t, p)
	started := make(chan struct{})
	release, unblock := releaseChannel(t)
	p.discover = func(context.Context) ([]device.Info, error) {
		close(started)
		<-release
		return []device.Info{{ID: p.id(0)}}, nil
	}
	discovered := make(chan error, 1)
	go func() {
		_, err := r.Devices(ctx)
		discovered <- err
	}()
	receive(t, started)
	done := make(chan error, 1)
	go func() { done <- r.Close() }()
	waitClosing(t, r)
	select {
	case err := <-done:
		t.Fatalf("shutdown finished before discovery returned: %v", err)
	default:
	}
	unblock()
	if err := receive(t, discovered); err != nil {
		t.Fatal(err)
	}
	if err := receive(t, done); err != nil {
		t.Fatal(err)
	}
}

func TestConcurrentCloseAndErrors(t *testing.T) {
	p := &fakeProvider{name: "fake", kind: device.KindCPU}
	err1, err2 := errors.New("first"), errors.New("second")
	var closeOrder []int
	devices := []*fakeDevice{
		{info: device.Info{ID: p.id(0)}, closeErr: err1, onClose: func() { closeOrder = append(closeOrder, 0) }},
		{info: device.Info{ID: p.id(1)}, closeErr: err2, onClose: func() { closeOrder = append(closeOrder, 1) }},
	}
	p.open = func(_ context.Context, id device.ID) (backend.Device, error) { return devices[id.Ordinal], nil }
	r := newRuntime(t, p)
	openExecution(t, r, p.id(0))
	openExecution(t, r, p.id(1))
	const n = 16
	results := make(chan error, n)
	for i := 0; i < n; i++ {
		go func() { results <- r.Close() }()
	}
	for i := 0; i < n; i++ {
		err := receive(t, results)
		expectError(t, err, err1)
		expectError(t, err, err2)
	}
	if len(closeOrder) != 2 || closeOrder[0] != 1 || closeOrder[1] != 0 {
		t.Fatalf("close order = %v", closeOrder)
	}
	for _, d := range devices {
		if d.closeCall.Load() != 1 {
			t.Fatal("device was not closed exactly once")
		}
	}
}

func TestRunErrorsCancellationAndPanic(t *testing.T) {
	r := newRuntime(t, cpu.New())
	_, e := openExecution(t, r, cpuID)
	var zero compute.Execution
	fn := func(context.Context, compute.KernelContext) error { return nil }
	expectError(t, zero.Run(ctx, fn), compute.ErrInvalidExecution)
	expectError(t, e.Run(ctx, nil), compute.ErrNilKernel)
	expectError(t, e.Run(nil, fn), compute.ErrInvalidContext)
	c, cancel := context.WithCancel(ctx)
	cancel()
	expectError(t, e.Run(c, func(context.Context, compute.KernelContext) error {
		t.Fatal("cancelled call entered")
		return nil
	}), context.Canceled)

	want := errors.New("kernel failed")
	if got := e.Run(ctx, func(context.Context, compute.KernelContext) error { return want }); got != want {
		t.Fatalf("kernel error changed: %v", got)
	}
	c, cancel = context.WithCancel(ctx)
	defer cancel()
	expectError(t, e.Run(c, func(c context.Context, _ compute.KernelContext) error {
		cancel()
		return c.Err()
	}), context.Canceled)

	c, cancel = context.WithCancel(ctx)
	defer cancel()
	if err := e.Run(c, func(context.Context, compute.KernelContext) error {
		cancel()
		return nil // successful completion despite concurrent cancellation
	}); err != nil {
		t.Fatalf("successful callback overridden: %v", err)
	}

	func() {
		defer func() {
			if got := recover(); got != want {
				t.Errorf("panic = %v, want %v", got, want)
			}
		}()
		_ = e.Run(ctx, func(context.Context, compute.KernelContext) error { panic(want) })
		t.Error("kernel panic was swallowed")
	}()
	// Panic must not leave the runtime lease outstanding.
	done := make(chan error, 1)
	go func() { done <- r.Close() }()
	if err := receive(t, done); err != nil {
		t.Fatal(err)
	}
}

func TestIndependentRunsCanOverlap(t *testing.T) {
	r := newRuntime(t, cpu.New())
	_, e := openExecution(t, r, cpuID)
	release, unblock := releaseChannel(t)
	started, done := make(chan struct{}, 2), make(chan error, 2)
	for i := 0; i < 2; i++ {
		go func() {
			done <- e.Run(ctx, func(context.Context, compute.KernelContext) error {
				started <- struct{}{}
				<-release
				return nil
			})
		}()
	}
	receive(t, started)
	receive(t, started)
	unblock()
	for i := 0; i < 2; i++ {
		if err := receive(t, done); err != nil {
			t.Fatal(err)
		}
	}
}

func BenchmarkExecutionRun(b *testing.B) {
	r := newRuntime(b, cpu.New())
	_, e := openExecution(b, r, cpuID)
	fn := func(context.Context, compute.KernelContext) error { return nil }
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := e.Run(ctx, fn); err != nil {
			b.Fatal(err)
		}
	}
}

func TestIndividualDeviceClose(t *testing.T) {
	r := newRuntime(t, cpu.New())
	d, e := openExecution(t, r, cpuID)
	_, other := openExecution(t, r, cpuID)
	gate, release := releaseChannel(t)
	started := make(chan struct{})
	active := make(chan error, 1)
	go func() {
		active <- e.Run(ctx, func(context.Context, compute.KernelContext) error { close(started); <-gate; return nil })
	}()
	receive(t, started)
	closed := make(chan error, 1)
	go func() { closed <- d.Close() }()
	deadline := time.Now().Add(time.Second)
	for d.Validate() == nil {
		if time.Now().After(deadline) {
			t.Fatal("device not closing")
		}
		runtime.Gosched()
	}
	expectError(t, e.Run(ctx, func(context.Context, compute.KernelContext) error { return nil }), compute.ErrClosed)
	if err := other.Run(ctx, func(context.Context, compute.KernelContext) error { return nil }); err != nil {
		t.Fatal(err)
	}
	select {
	case <-closed:
		t.Fatal("device closed while work active")
	default:
	}
	release()
	if err := receive(t, active); err != nil {
		t.Fatal(err)
	}
	if err := receive(t, closed); err != nil {
		t.Fatal(err)
	}
	if err := d.Close(); err != nil {
		t.Fatal(err)
	}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
}
func TestPartialDiscovery(t *testing.T) {
	bad := &fakeProvider{name: "missing", kind: device.KindCUDA, discover: func(context.Context) ([]device.Info, error) { return nil, backend.ErrUnavailable }}
	r, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithBackend(bad))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	_, err = r.Devices(ctx)
	expectError(t, err, backend.ErrUnavailable)
	report, err := r.Discover(ctx)
	if err != nil || len(report.Devices) != 1 || len(report.Failures) != 1 {
		t.Fatalf("%+v %v", report, err)
	}
	expectError(t, report.Failures[0].Err, backend.ErrUnavailable)
}
