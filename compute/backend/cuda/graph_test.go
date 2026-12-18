package cuda

import (
	"context"
	"errors"
	"fmt"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"os"
	"testing"
)

func TestCUDAVectorGraph(t *testing.T) {
	_, e, _ := setupNativeCUDA(t)
	ctx := context.Background()
	xb, x := allocVector[float64](t, e, 3)
	defer xb.Close()
	yb, y := allocVector[float64](t, e, 3)
	defer yb.Close()
	check(t, transfer.Upload(ctx, x, []float64{1, 2, 3}))
	check(t, transfer.Upload(ctx, y, []float64{1, 1, 1}))
	g, err := PrepareVectorGraph(ctx, e, GraphAXPY(y, x, 1), GraphScale(y, 2))
	if errors.Is(err, backend.ErrUnsupportedCapability) && os.Getenv("CUDA_REQUIRE_GRAPH") != "1" {
		t.Skip("optional graph API unavailable")
	}
	check(t, err)
	defer g.Close()
	s, err := e.NewStream(ctx)
	check(t, err)
	defer s.Close()
	check(t, g.Launch(ctx, s))
	check(t, g.Launch(ctx, s))
	check(t, s.Synchronize(ctx))
	got := make([]float64, 3)
	check(t, transfer.Download(ctx, got, y))
	assertHardwareVector(t, got, []float64{10, 16, 22}, "graph")
	check(t, xb.Close())
	if err := g.Launch(ctx, s); !errors.Is(err, memory.ErrClosed) {
		t.Fatalf("launch with released operand: %v", err)
	}
	check(t, g.Close())
}

// BenchmarkCUDAGraph compares a batch of completed Scale kernels against
// prepared host submission and native graph replay. Capture is untimed.
func BenchmarkCUDAGraph(b *testing.B) {
	e, reason := benchmarkExecution(b, New(), Kernels(), true)
	if e == nil {
		if os.Getenv("CUDA_REQUIRE_GPU") == "1" {
			b.Fatal(reason)
		}
		b.Skip(reason)
	}
	ctx := context.Background()
	ops := vector.Float64()
	const batch = 32
	for _, n := range []int{1024, 1 << 20} {
		for _, mode := range []string{"Async", "Prepared", "Graph"} {
			b.Run(fmt.Sprintf("N=%d/Batch=%d/%s", n, batch, mode), func(b *testing.B) {
				buf, err := e.Allocate(ctx, n*8)
				benchmarkCheck(b, err)
				defer buf.Close()
				x, err := view.NewBufferVector[float64](buf, n)
				benchmarkCheck(b, err)
				benchmarkCheck(b, transfer.Upload(ctx, x, make([]float64, n)))
				s, err := e.NewStream(ctx)
				benchmarkCheck(b, err)
				defer s.Close()
				var prepared *vector.PreparedScale[float64]
				var g *VectorGraph
				switch mode {
				case "Prepared":
					prepared, err = ops.PrepareScale(ctx, e, x)
					benchmarkCheck(b, err)
				case "Graph":
					commands := make([]GraphCommand[float64], batch)
					for i := range commands {
						commands[i] = GraphScale(x, 1.0)
					}
					g, err = PrepareVectorGraph(ctx, e, commands...)
					if errors.Is(err, backend.ErrUnsupportedCapability) && os.Getenv("CUDA_REQUIRE_GRAPH") != "1" {
						b.Skip("optional graph API unavailable")
					}
					benchmarkCheck(b, err)
					defer g.Close()
				}
				run := func() {
					switch mode {
					case "Async":
						for i := 0; i < batch; i++ {
							benchmarkCheck(b, ops.ScaleAsync(ctx, s, x, 1))
						}
					case "Prepared":
						for i := 0; i < batch; i++ {
							benchmarkCheck(b, prepared.Submit(ctx, s, 1))
						}
					case "Graph":
						benchmarkCheck(b, g.Launch(ctx, s))
					}
					benchmarkCheck(b, s.Synchronize(ctx))
				}
				run()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					run()
				}
				b.StopTimer()
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batch), "ns/kernel")
			})
		}
	}
}
