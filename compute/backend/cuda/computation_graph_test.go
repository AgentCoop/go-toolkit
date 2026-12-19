package cuda

import (
	"context"
	"errors"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/graph"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func TestCUDAComputationGraph(t *testing.T) {
	_, e, _ := setupNativeCUDA(t)
	ctx := context.Background()
	xb, x := allocVector[float64](t, e, 3)
	defer xb.Close()
	yb, y := allocVector[float64](t, e, 3)
	defer yb.Close()
	rb, r := allocVector[float64](t, e, 1)
	defer rb.Close()
	check(t, transfer.Upload(ctx, x, []float64{1, 2, 3}))
	check(t, transfer.Upload(ctx, y, []float64{4, 5, 6}))
	b := graph.NewBuilder()
	ops := vector.Float64()
	_, err := b.Add(graph.Command{Name: "scale x", Accesses: []graph.Access{{Region: x.Region(), Mode: graph.ReadWrite}}, Submit: func(c context.Context, s *compute.Stream) error { return ops.ScaleAsync(c, s, x, 2) }})
	check(t, err)
	_, err = b.Add(graph.Command{Name: "scale y", Accesses: []graph.Access{{Region: y.Region(), Mode: graph.ReadWrite}}, Submit: func(c context.Context, s *compute.Stream) error { return ops.ScaleAsync(c, s, y, 3) }})
	check(t, err)
	_, err = b.Add(graph.Command{Name: "dot", Accesses: []graph.Access{{Region: x.Region(), Mode: graph.Read}, {Region: y.Region(), Mode: graph.Read}, {Region: r.Region(), Mode: graph.Write}}, Submit: func(c context.Context, s *compute.Stream) error { return ops.DotAsync(c, s, x, y, r) }})
	check(t, err)
	g, err := b.Build()
	check(t, err)
	ex, err := graph.Compile(ctx, e, g, graph.CompileOptions{MaxStreams: 2})
	check(t, err)
	defer ex.Close()
	if ex.LaneCount() != 2 {
		t.Fatal(ex.LaneCount())
	}
	check(t, ex.Run(ctx))
	got := make([]float64, 1)
	check(t, transfer.Download(ctx, got, r))
	assertHardwareVector(t, got, []float64{192}, "computation graph")
	check(t, ex.Run(ctx))
	check(t, transfer.Download(ctx, got, r))
	assertHardwareVector(t, got, []float64{1152}, "graph replay")
}

func TestCUDAComputationGraphRegions(t *testing.T) {
	_, e, _ := setupNativeCUDA(t)
	buffer, v := allocVector[float64](t, e, 8)
	defer buffer.Close()
	middle, err := v.Slice(2, 5)
	check(t, err)
	overlapping, err := view.NewBufferRegion(buffer, 3*8, 2*8)
	check(t, err)
	disjoint, err := view.NewBufferRegion(buffer, 0, 2*8)
	check(t, err)
	if !middle.Region().Overlaps(overlapping) || middle.Region().Overlaps(disjoint) {
		t.Fatal("native buffer interval overlap")
	}
	if _, err := view.NewBufferRegion(buffer, buffer.Size(), 1); !errors.Is(err, view.ErrBounds) {
		t.Fatal(err)
	}
	check(t, buffer.Close())
	if err := middle.Region().ValidateFor(e); !errors.Is(err, memory.ErrClosed) {
		t.Fatal(err)
	}
}
