package view_test

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
	"go-toolkit/compute/view"
	"testing"
)

func TestRegions(t *testing.T) {
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()))
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()
	d, err := rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"})
	if err != nil {
		t.Fatal(err)
	}
	e, err := rt.Execution(d)
	if err != nil {
		t.Fatal(err)
	}
	raw := make([]float64, 10)
	a, err := view.NewStridedVector(d, raw, 8, 4, -2)
	if err != nil {
		t.Fatal(err)
	}
	b, err := view.NewVector(d, raw[3:4])
	if err != nil {
		t.Fatal(err)
	}
	c, err := view.NewVector(d, raw[:2])
	if err != nil {
		t.Fatal(err)
	}
	empty, err := view.NewVector(d, raw[:0])
	if err != nil {
		t.Fatal(err)
	}
	if !a.Region().Overlaps(b.Region()) || a.Region().Overlaps(c.Region()) || a.Region().Overlaps(empty.Region()) || !empty.Region().Empty() {
		t.Fatal("footprints")
	}
	if err := a.Region().ValidateFor(e); err != nil {
		t.Fatal(err)
	}
	offsets, indices, values := []int32{0, 1, 1}, []int32{0}, []float64{3}
	csr, err := view.NewCSR(d, 2, 2, offsets, indices, values)
	if err != nil {
		t.Fatal(err)
	}
	index, err := view.NewVector(d, indices)
	if err != nil {
		t.Fatal(err)
	}
	regions := csr.Regions()
	if len(regions) != 3 || !regions[2].Overlaps(index.Region()) || regions[0].Overlaps(index.Region()) {
		t.Fatal("sparse components")
	}
}
