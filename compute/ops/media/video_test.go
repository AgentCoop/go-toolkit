package media_test

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/media"
	"go-toolkit/compute/view"
	"go-toolkit/media/video/frame"
	"testing"
)

func TestCPU(t *testing.T) {
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()
	dev, err := rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"})
	if err != nil {
		t.Fatal(err)
	}
	ex, err := rt.Execution(dev)
	if err != nil {
		t.Fatal(err)
	}
	src := []byte{255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255}
	dst := make([]byte, 6)
	a, _ := view.NewVector(dev, src)
	b, _ := view.NewVector(dev, dst)
	if err = media.Transform(ctx, ex, b, a, media.Spec{Width: 2, Height: 2, OutWidth: 2, OutHeight: 2, Source: frame.RGBA, Destination: frame.NV12}); err != nil {
		t.Fatal(err)
	}
	if dst[0] != 63 || dst[4] != 102 || dst[5] != 240 {
		t.Fatal(dst)
	}
	st, err := ex.NewStream(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	clear(dst)
	if err = media.TransformAsync(ctx, st, b, a, media.Spec{Width: 2, Height: 2, OutWidth: 2, OutHeight: 2, Source: frame.RGBA, Destination: frame.NV12}); err != nil {
		t.Fatal(err)
	}
	if err = st.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	if dst[0] != 63 || dst[4] != 102 || dst[5] != 240 {
		t.Fatal(dst)
	}
}
