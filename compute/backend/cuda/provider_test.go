package cuda

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func TestProviderLifecycle(t *testing.T) {
	ctx := context.Background()
	f := &fakeDriver{major: 6, minor: 1}
	rt, exec, info := setupFakeCUDA(t, f)
	if info.Name != "fake NVIDIA" || info.CapacityBytes != 5<<30 {
		t.Fatal(info)
	}
	b, v := allocVector[float64](t, exec, 2)
	check(t, transfer.Upload(ctx, v, []float64{1, 2}))
	check(t, vector.Scale64(ctx, exec, v, 2))
	other, err := rt.Open(ctx, info.ID)
	check(t, err)
	otherExec, err := rt.Execution(other)
	check(t, err)
	if err := vector.Scale64(ctx, otherExec, v, 2); !errors.Is(err, view.ErrDeviceMismatch) {
		t.Fatal(err)
	}
	check(t, rt.Close())
	check(t, b.Close())
	if f.destroyed != 2 || len(f.allocs) != 0 {
		t.Fatal("context leak")
	}
}

func TestBufferCloseSerializesWithNativeKernel(t *testing.T) {
	ctx := context.Background()
	f := &fakeDriver{major: 6, minor: 1, launchStarted: make(chan struct{}), launchRelease: make(chan struct{})}
	rt, exec, _ := setupFakeCUDA(t, f)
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
	_, exec, _ := setupFakeCUDA(t, &fakeDriver{major: 6, minor: 1})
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
