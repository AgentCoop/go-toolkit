package compute_test

import (
	"context"
	"errors"
	"math"
	"reflect"
	"testing"
	"time"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/stream"
	"go-toolkit/compute/view"
)

func streamCheck(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
func streamSetup(t *testing.T) (*compute.Runtime, *compute.Execution) {
	t.Helper()
	ctx := context.Background()
	r, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	streamCheck(t, err)
	d, err := r.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"})
	streamCheck(t, err)
	e, err := r.Execution(d)
	streamCheck(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r, e
}

func TestCPUStreamOrderAndDependencies(t *testing.T) {
	ctx := context.Background()
	_, exec := streamSetup(t)
	a, err := exec.NewStream(ctx)
	streamCheck(t, err)
	defer a.Close()
	b, err := exec.NewStream(ctx)
	streamCheck(t, err)
	defer b.Close()
	xData, yData := []float64{1, 2, 3}, []float64{10, 20, 30}
	x, err := view.NewVector(exec.Device(), xData)
	streamCheck(t, err)
	y, err := view.NewVector(exec.Device(), yData)
	streamCheck(t, err)
	// An explicitly blocked task proves Submit and Record do not block
	// the caller or execute later kernels before their prerequisites.
	gate := make(chan struct{})
	defer func() {
		select {
		case <-gate:
		default:
			close(gate)
		}
	}()
	streamCheck(t, a.Submit(ctx, func(context.Context, compute.KernelContext) error { <-gate; return nil }))
	streamCheck(t, vector.ScaleAsync64(ctx, a, x, 2))
	event, err := a.Record(ctx)
	streamCheck(t, err)
	ready, err := event.Ready()
	streamCheck(t, err)
	if ready {
		t.Fatal("blocked stream reported ready")
	}
	streamCheck(t, vector.ScaleAsync64(ctx, b, y, 3))
	streamCheck(t, b.WaitEvent(ctx, event))
	streamCheck(t, event.Close())
	streamCheck(t, vector.AXPYAsync64(ctx, b, y, x, 1))
	close(gate)
	streamCheck(t, b.Synchronize(ctx))
	if !reflect.DeepEqual(yData, []float64{32, 64, 96}) {
		t.Fatal(yData)
	}
	if _, err := event.Ready(); !errors.Is(err, stream.ErrClosed) {
		t.Fatalf("closed event: %v", err)
	}
	streamCheck(t, b.Close())
	if err := vector.ScaleAsync64(ctx, b, y, 2); !errors.Is(err, stream.ErrClosed) {
		t.Fatalf("closed stream: %v", err)
	}
}

func TestStreamCancellationAndRuntimeDrain(t *testing.T) {
	ctx := context.Background()
	rt, exec := streamSetup(t)
	s, err := exec.NewStream(ctx)
	streamCheck(t, err)
	gate := make(chan struct{})
	defer func() {
		select {
		case <-gate:
		default:
			close(gate)
		}
	}()
	data := []float64{1}
	v, err := view.NewVector(exec.Device(), data)
	streamCheck(t, err)
	streamCheck(t, s.Submit(ctx, func(context.Context, compute.KernelContext) error { <-gate; return nil }))
	streamCheck(t, vector.ScaleAsync64(ctx, s, v, 5))
	wait, cancel := context.WithTimeout(ctx, 10*time.Millisecond)
	defer cancel()
	if err := s.Synchronize(wait); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("wait cancellation: %v", err)
	}
	if err := vector.ScaleAsync64(wait, s, v, 2); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("admission cancellation: %v", err)
	}
	closed := make(chan error, 1)
	go func() { closed <- rt.Close() }()
	select {
	case err := <-closed:
		t.Fatalf("runtime closed before accepted work: %v", err)
	case <-time.After(10 * time.Millisecond):
	}
	close(gate)
	streamCheck(t, <-closed)
	if data[0] != 5 {
		t.Fatalf("accepted work lost: %v", data)
	}
	if _, err := exec.NewStream(ctx); !errors.Is(err, compute.ErrClosed) {
		t.Fatalf("new stream after runtime close: %v", err)
	}
}

func TestStreamDeferredErrorsAndForeignEvent(t *testing.T) {
	ctx := context.Background()
	_, exec := streamSetup(t)
	s, err := exec.NewStream(ctx)
	streamCheck(t, err)
	failure := errors.New("test failure")
	streamCheck(t, s.Submit(ctx, func(context.Context, compute.KernelContext) error { return failure }))
	ran := false
	streamCheck(t, s.Submit(ctx, func(context.Context, compute.KernelContext) error { ran = true; return nil }))
	e, err := s.Record(ctx)
	streamCheck(t, err)
	defer e.Close()
	_, other := streamSetup(t)
	b, err := other.NewStream(ctx)
	streamCheck(t, err)
	defer b.Close()
	if err := b.WaitEvent(ctx, e); !errors.Is(err, stream.ErrForeignEvent) {
		t.Fatalf("foreign event: %v", err)
	}
	if err := e.Wait(ctx); !errors.Is(err, failure) {
		t.Fatalf("deferred error: %v", err)
	}
	if err := s.Close(); !errors.Is(err, failure) {
		t.Fatalf("close error: %v", err)
	}
	if ran {
		t.Fatal("work after failure was not skipped")
	}
}

func TestCPUStreamScalarOperations(t *testing.T) {
	ctx := context.Background()
	_, exec := streamSetup(t)
	s, err := exec.NewStream(ctx)
	streamCheck(t, err)
	defer s.Close()
	x, err := view.NewVector(exec.Device(), []complex128{1 + 2i, 3 + 4i})
	streamCheck(t, err)
	d := []complex128{0}
	out, err := view.NewVector(exec.Device(), d)
	streamCheck(t, err)
	data := []float64{0, 0, 0}
	norms, err := view.NewVector(exec.Device(), data)
	streamCheck(t, err)
	l1, err := norms.Slice(0, 1)
	streamCheck(t, err)
	l2, err := norms.Slice(1, 2)
	streamCheck(t, err)
	li, err := norms.Slice(2, 3)
	streamCheck(t, err)
	o := vector.Complex128()
	streamCheck(t, o.DotConjAsync(ctx, s, x, x, out))
	streamCheck(t, o.Norm1Async(ctx, s, x, l1))
	streamCheck(t, o.Norm2Async(ctx, s, x, l2))
	streamCheck(t, o.NormInfAsync(ctx, s, x, li))
	streamCheck(t, o.ScaleByScalarAsync(ctx, s, x, out))
	streamCheck(t, s.Synchronize(ctx))
	if d[0] != 30 || x.At(0) != 30+60i || x.At(1) != 90+120i {
		t.Fatalf("scalar result: %v %v", d, x.At(0))
	}
	if math.Abs(data[0]-(math.Sqrt(5)+5)) > 1e-14 || math.Abs(data[1]-math.Sqrt(30)) > 1e-14 || data[2] != 5 {
		t.Fatalf("norms: %v", data)
	}
}

func TestStreamRequiresExplicitProviderCapability(t *testing.T) {
	// Even a CPU device must implement the stream factory. The runtime
	// must not invent a software scheduler for an unrelated backend.
	p := &fakeProvider{name: "sync-only", kind: device.KindCPU}
	r := newRuntime(t, p)
	_, exec := openExecution(t, r, p.id(0))
	if _, err := exec.NewStream(context.Background()); !errors.Is(err, backend.ErrUnsupportedCapability) {
		t.Fatalf("sync-only provider: %v", err)
	}
}

func TestStreamCallbackRetainsNativeQueueContract(t *testing.T) {
	_, exec := streamSetup(t)
	ctx := context.Background()
	s, err := exec.NewStream(ctx)
	streamCheck(t, err)
	defer s.Close()
	streamCheck(t, s.Submit(ctx, func(c context.Context, k compute.KernelContext) error {
		if k.NativeStream() != nil {
			return errors.New("CPU software callback received a native queue")
		}
		if k.Info().ID != exec.Device().ID() {
			return errors.New("incorrect device binding")
		}
		return nil
	}))
	streamCheck(t, s.Synchronize(ctx))
}
