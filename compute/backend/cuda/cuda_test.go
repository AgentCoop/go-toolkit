package cuda

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"reflect"
	"sync"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// fakeDriver exercises the provider, memory, typed views, dispatch and launch
// arguments without pretending that actual CUDA execution has been tested.
type fakeDriver struct {
	mu            sync.Mutex
	next          uintptr
	ptr           uint64
	allocs        map[uintptr]map[uint64][]byte
	modules       int
	destroyed     int
	launches      int
	launchErr     error
	launchStarted chan struct{}
	launchRelease chan struct{}
	major, minor  int
}

func (f *fakeDriver) init() error         { return nil }
func (f *fakeDriver) count() (int, error) { return 1, nil }
func (f *fakeDriver) info(int) (gpuInfo, error) {
	return gpuInfo{"fake Pascal", 5 << 30, f.major, f.minor}, nil
}
func (f *fakeDriver) create(int) (uintptr, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.next++
	if f.allocs == nil {
		f.allocs = make(map[uintptr]map[uint64][]byte)
	}
	f.allocs[f.next] = make(map[uint64][]byte)
	return f.next, nil
}
func (f *fakeDriver) destroy(ctx uintptr) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.allocs, ctx)
	f.destroyed++
	return nil
}
func (f *fakeDriver) alloc(ctx uintptr, size int) (uint64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.ptr += uint64(size) + 4096
	f.allocs[ctx][f.ptr] = make([]byte, size)
	return f.ptr, nil
}
func (f *fakeDriver) free(ctx uintptr, ptr uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, ok := f.allocs[ctx][ptr]; !ok {
		return errors.New("invalid fake free")
	}
	delete(f.allocs[ctx], ptr)
	return nil
}
func (f *fakeDriver) lookup(ctx uintptr, ptr uint64, n int) []byte {
	for base, data := range f.allocs[ctx] {
		if ptr >= base && ptr-base <= uint64(len(data)) && uint64(n) <= uint64(len(data))-(ptr-base) {
			return data[int(ptr-base) : int(ptr-base)+n]
		}
	}
	panic("fake native pointer out of bounds")
}
func (f *fakeDriver) read(ctx uintptr, ptr uint64, dst []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	copy(dst, f.lookup(ctx, ptr, len(dst)))
	return nil
}
func (f *fakeDriver) write(ctx uintptr, ptr uint64, src []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	copy(f.lookup(ctx, ptr, len(src)), src)
	return nil
}
func (f *fakeDriver) module(ctx uintptr, image []byte) (uintptr, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(image) < 4 || string(image[:4]) != "\x7fELF" {
		return 0, errors.New("invalid image")
	}
	f.modules++
	return 1, nil
}
func (f *fakeDriver) launch(ctx, mod uintptr, name string, a launchArgs) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.launches++
	if f.launchStarted != nil {
		close(f.launchStarted)
		<-f.launchRelease
	}
	if f.launchErr != nil {
		return f.launchErr
	}
	n := a.n
	size := 8
	if a.f32 {
		size = 4
	}
	read := func(p uint64) float64 {
		b := f.lookup(ctx, p, size)
		if a.f32 {
			return float64(math.Float32frombits(binary.LittleEndian.Uint32(b)))
		}
		return math.Float64frombits(binary.LittleEndian.Uint64(b))
	}
	write := func(p uint64, v float64) {
		b := f.lookup(ctx, p, size)
		if a.f32 {
			binary.LittleEndian.PutUint32(b, math.Float32bits(float32(v)))
		} else {
			binary.LittleEndian.PutUint64(b, math.Float64bits(v))
		}
	}
	for i := 0; i < n; i++ {
		yp := a.y + uint64(i*a.ys*size)
		xp := a.x + uint64(i*a.xs*size)
		switch name {
		case "axpy_f32", "axpy_f64":
			write(yp, read(yp)+a.alpha*read(xp))
		case "scale_f32", "scale_f64":
			write(yp, a.alpha*read(yp))
		case "copy_f32", "copy_f64":
			write(yp, read(xp))
		default:
			return errors.New("unexpected kernel name")
		}
	}
	return nil
}

func check(t *testing.T, e error) {
	t.Helper()
	if e != nil {
		t.Fatal(e)
	}
}
func setup(t *testing.T, p *Provider) (*compute.Runtime, *compute.Execution, device.Info) {
	t.Helper()
	ctx := context.Background()
	rt, e := compute.New(ctx, compute.Options{}.WithBackend(p), compute.Options{}.WithKernels(Kernels()))
	check(t, e)
	t.Cleanup(func() { check(t, rt.Close()) })
	devices, e := rt.Devices(ctx)
	if errors.Is(e, backend.ErrUnavailable) || e == nil && len(devices) == 0 {
		if os.Getenv("CUDA_REQUIRE_GPU") == "1" {
			t.Fatalf("CUDA required: %v", e)
		}
		t.Skipf("CUDA unavailable: %v", e)
	}
	check(t, e)
	var selected device.Info
	for _, info := range devices {
		if info.HasFeature(sm61) {
			selected = info
			break
		}
	}
	if selected.ID.Kind == "" {
		selected = devices[0]
	}
	dev, e := rt.Open(ctx, selected.ID)
	check(t, e)
	exec, e := rt.Execution(dev)
	check(t, e)
	return rt, exec, selected
}

func allocVector[T realNumber](t *testing.T, exec *compute.Execution, n int) (*compute.Buffer, view.Vector[T]) {
	t.Helper()
	b, e := exec.Allocate(context.Background(), n*view.DTypeOf[T]().Size())
	check(t, e)
	v, e := view.NewBufferVector[T](b, n)
	check(t, e)
	return b, v
}

func exercise[T realNumber](t *testing.T, exec *compute.Execution, o vector.Operations[T]) {
	t.Helper()
	ctx := context.Background()
	xb, x := allocVector[T](t, exec, 4)
	defer xb.Close()
	yb, y := allocVector[T](t, exec, 4)
	defer yb.Close()
	check(t, transfer.Upload(ctx, x, []T{1, 2, 3, 4}))
	check(t, transfer.Upload(ctx, y, []T{10, 20, 30, 40}))
	check(t, o.AXPY(ctx, exec, y, x, 2))
	got := make([]T, 4)
	check(t, transfer.Download(ctx, got, y))
	if !reflect.DeepEqual(got, []T{12, 24, 36, 48}) {
		t.Fatalf("AXPY got %v", got)
	}
	rev, e := x.Reverse()
	check(t, e)
	check(t, o.Copy(ctx, exec, y, rev))
	check(t, o.Scale(ctx, exec, y, 2))
	check(t, o.AXPY(ctx, exec, y, y, 1))
	check(t, transfer.Download(ctx, got, y))
	if !reflect.DeepEqual(got, []T{16, 12, 8, 4}) {
		t.Fatalf("strided/alias got %v", got)
	}
	a, e := y.Slice(0, 3)
	check(t, e)
	b, e := y.Slice(1, 4)
	check(t, e)
	if err := o.Copy(ctx, exec, a, b); !errors.Is(err, vector.ErrAliasing) {
		t.Fatalf("alias: %v", err)
	}
	d, e := descriptor.NewStrided(view.DTypeOf[T](), descriptor.Shape{4}, []int{0})
	check(t, e)
	dense, e := view.FromBuffer[T](xb, 1, d)
	check(t, e)
	broadcast, e := dense.AsVector()
	check(t, e)
	check(t, o.Copy(ctx, exec, y, broadcast))
	check(t, transfer.Download(ctx, got, y))
	if !reflect.DeepEqual(got, []T{2, 2, 2, 2}) {
		t.Fatalf("broadcast got %v", got)
	}
	if err := o.Scale(ctx, exec, broadcast, 2); !errors.Is(err, vector.ErrOverlappingOutput) {
		t.Fatalf("overlap: %v", err)
	}
	if _, err := o.Dot(ctx, exec, x, y); !errors.Is(err, dispatch.ErrUnsupportedKernel) {
		t.Fatalf("dot: %v", err)
	}
	if _, ok := y.ContiguousData(); ok {
		t.Fatal("device view exposed host storage")
	}
	func() {
		defer func() {
			if recover() != view.ErrHostAccess {
				t.Error("expected host access panic")
			}
		}()
		_ = y.At(0)
	}()
	if err := transfer.Download(ctx, make([]T, 3), y); !errors.Is(err, memory.ErrBounds) {
		t.Fatalf("length: %v", err)
	}
	if err := transfer.Download(ctx, got, rev); !errors.Is(err, view.ErrNotContiguous) {
		t.Fatalf("stride: %v", err)
	}
	check(t, yb.Close())
	if err := o.Scale(ctx, exec, y, 2); !errors.Is(err, memory.ErrClosed) {
		t.Fatalf("closed: %v", err)
	}
	empty, e0 := allocVector[T](t, exec, 0)
	defer empty.Close()
	check(t, o.Scale(ctx, exec, e0, 2))
	check(t, transfer.Upload(ctx, e0, []T{}))
}

func TestFakeCUDA(t *testing.T) {
	f := &fakeDriver{major: 6, minor: 1}
	rt, exec, info := setup(t, &Provider{api: f})
	if info.Name != "fake Pascal" || info.CapacityBytes != 5<<30 {
		t.Fatal(info)
	}
	exercise(t, exec, vector.Float32())
	exercise(t, exec, vector.Float64())
	if f.modules != 1 {
		t.Fatalf("module cached: got %d", f.modules)
	}
	b, v := allocVector[float64](t, exec, 2)
	other, e := rt.Open(context.Background(), info.ID)
	check(t, e)
	otherExec, e := rt.Execution(other)
	check(t, e)
	if err := vector.Scale64(context.Background(), otherExec, v, 2); !errors.Is(err, view.ErrDeviceMismatch) {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := vector.Scale64(ctx, exec, v, 2); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	f.launchErr = errors.New("fake launch failure")
	before := f.launches
	if err := vector.Scale64(context.Background(), exec, v, 2); !errors.Is(err, f.launchErr) {
		t.Fatal(err)
	}
	if f.launches != before+1 {
		t.Fatal("retry after launch failure")
	}
	check(t, rt.Close())
	check(t, b.Close())
	if f.destroyed != 2 || len(f.allocs) != 0 {
		t.Fatal("context leak")
	}
}
func TestWrongArchitecture(t *testing.T) {
	_, exec, _ := setup(t, &Provider{api: &fakeDriver{major: 8, minor: 6}})
	b, v := allocVector[float64](t, exec, 2)
	defer b.Close()
	if err := vector.Scale64(context.Background(), exec, v, 2); !errors.Is(err, dispatch.ErrUnsupportedKernel) {
		t.Fatal(err)
	}
}
func TestCUDAHardware(t *testing.T) {
	_, exec, info := setup(t, New())
	t.Logf("device: %s (%v)", info.Name, info.Features)
	b, e := exec.Allocate(context.Background(), 4)
	check(t, e)
	defer b.Close()
	check(t, b.Write(context.Background(), 0, []byte{1, 2, 3, 4}))
	out := make([]byte, 4)
	check(t, b.Read(context.Background(), 0, out))
	if !reflect.DeepEqual(out, []byte{1, 2, 3, 4}) {
		t.Fatal(out)
	}
	if !info.HasFeature(sm61) {
		t.Skip("vector cubin targets SM 6.1")
	}
	exercise(t, exec, vector.Float32())
	exercise(t, exec, vector.Float64())
}

func TestBufferCloseSerializesWithNativeKernel(t *testing.T) {
	ctx := context.Background()
	f := &fakeDriver{major: 6, minor: 1, launchStarted: make(chan struct{}), launchRelease: make(chan struct{})}
	rt, exec, _ := setup(t, &Provider{api: f})
	b, v := allocVector[float64](t, exec, 2)
	check(t, transfer.Upload(ctx, v, []float64{1, 2}))
	result := make(chan error, 1)
	go func() { result <- vector.Scale64(ctx, exec, v, 3) }()
	<-f.launchStarted
	bufferDone := make(chan error, 1)
	runtimeDone := make(chan error, 1)
	go func() { bufferDone <- b.Close() }()
	go func() { runtimeDone <- rt.Close() }()
	close(f.launchRelease)
	check(t, <-result)
	check(t, <-bufferDone)
	check(t, <-runtimeDone)
	if f.destroyed != 1 || len(f.allocs) != 0 {
		t.Fatal("context leak")
	}
}

func TestBufferMetadata(t *testing.T) {
	ctx := context.Background()
	_, exec, _ := setup(t, &Provider{api: &fakeDriver{major: 6, minor: 1}})
	b, v := allocVector[float64](t, exec, 6)
	defer b.Close()
	if err := b.Write(ctx, 48, []byte{1}); !errors.Is(err, memory.ErrBounds) {
		t.Fatal(err)
	}
	if _, err := view.NewBufferVector[float64](b, 7); !errors.Is(err, view.ErrBounds) {
		t.Fatal(err)
	}
	copied := *b
	if err := copied.Validate(); !errors.Is(err, memory.ErrInvalidBuffer) {
		t.Fatal(err)
	}
	d, e := v.Dense().Reshape(descriptor.Shape{2, 3})
	check(t, e)
	m, e := d.AsMatrix()
	check(t, e)
	col, e := m.Col(1)
	check(t, e)
	check(t, transfer.Upload(ctx, v, []float64{1, 2, 3, 4, 5, 6}))
	check(t, vector.Scale64(ctx, exec, col, 2))
	got := make([]float64, 6)
	check(t, transfer.Download(ctx, got, v))
	if !reflect.DeepEqual(got, []float64{1, 4, 3, 4, 10, 6}) {
		t.Fatal(got)
	}
}
