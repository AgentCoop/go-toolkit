package cuda

import (
	"context"
	"errors"
	"os"
	"reflect"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func check(t *testing.T, e error) {
	t.Helper()
	if e != nil {
		t.Fatal(e)
	}
}

// setupFakeCUDA requires a working simulated provider, independent of GPU
// availability or the CUDA_REQUIRE_GPU setting.
func setupFakeCUDA(t *testing.T, f *fakeDriver) (*compute.Runtime, *compute.Execution, device.Info) {
	t.Helper()
	return setupCUDA(t, &Provider{api: f}, true)
}

// setupNativeCUDA allows ordinary CPU-only test runs to skip hardware tests.
// Strict hardware runs fail rather than skip if the NVIDIA driver is missing.
func setupNativeCUDA(t *testing.T) (*compute.Runtime, *compute.Execution, device.Info) {
	t.Helper()
	return setupCUDA(t, New(), os.Getenv("CUDA_REQUIRE_GPU") == "1")
}

func setupCUDA(t *testing.T, p *Provider, required bool) (*compute.Runtime, *compute.Execution, device.Info) {
	t.Helper()
	ctx := context.Background()
	rt, e := compute.New(ctx, compute.Options{}.WithBackend(p), compute.Options{}.WithKernels(Kernels()))
	check(t, e)
	t.Cleanup(func() { check(t, rt.Close()) })
	devices, e := rt.Devices(ctx)
	if errors.Is(e, backend.ErrUnavailable) || e == nil && len(devices) == 0 {
		if required {
			t.Fatalf("CUDA required: %v", e)
		}
		t.Skipf("CUDA unavailable: %v", e)
	}
	check(t, e)
	var selected device.Info
	for _, info := range devices {
		if info.HasFeature(vectorPTX) {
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

// exerciseVectorOperations runs the same operator contract against either
// the simulated driver or the actual GPU.
func exerciseVectorOperations[T realNumber](t *testing.T, exec *compute.Execution, o vector.Operations[T]) {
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
