package plan_test

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/plan"
	"go-toolkit/compute/view"
)

func TestPreparedPipeline(t *testing.T) {
	ctx := context.Background()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	check(err)
	defer rt.Close()
	d, err := rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"})
	check(err)
	e, err := rt.ExecutionWithOptions(d, compute.ExecutionOptions{Deterministic: true})
	check(err)
	x, err := view.NewVector(d, []float64{1, 2, 3})
	check(err)
	data := []float64{1, 1, 1}
	y, err := view.NewVector(d, data)
	check(err)
	o := vector.Float64()
	ax, err := o.PrepareAXPY(ctx, e, y, x)
	check(err)
	sc, err := o.PrepareScale(ctx, e, y)
	check(err)
	p, err := plan.New(e, func(c context.Context, s *compute.Stream) error { return ax.Submit(c, s, 1) }, func(c context.Context, s *compute.Stream) error { return sc.Submit(c, s, 2) })
	check(err)
	s, err := e.NewStream(ctx)
	check(err)
	defer s.Close()
	check(p.Submit(ctx, s))
	event, err := p.Record(ctx, s)
	check(err)
	defer event.Close()
	check(event.Wait(ctx))
	if !reflect.DeepEqual(data, []float64{10, 16, 22}) {
		t.Fatal(data)
	}
	check(d.Close())
	if err := ax.Run(ctx, 1); !errors.Is(err, compute.ErrClosed) {
		t.Fatal(err)
	}
}
