package cuda

import (
	"context"
	"fmt"
	"os"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// BenchmarkCUDAStreamBatch compares synchronous resident kernels to batches
// of native asynchronous launches. Both paths wait for the same completed
// operations; transfers, allocation and initial module JIT are untimed.
func BenchmarkCUDAStreamBatch(b *testing.B) {
	exec, reason := benchmarkExecution(b, New(), Kernels(), true)
	if exec == nil {
		if os.Getenv("CUDA_REQUIRE_GPU") == "1" {
			b.Fatal(reason)
		}
		b.Skip(reason)
	}
	ctx := context.Background()
	for _, n := range []int{1024, 1 << 20} {
		for _, batch := range []int{1, 32, 128} {
			for _, async := range []bool{false, true} {
				label := "Sync"
				if async {
					label = "Async"
				}
				b.Run(fmt.Sprintf("N=%d/Batch=%d/%s", n, batch, label), func(b *testing.B) {
					benchmarkStreamBatch(b, ctx, exec, n, batch, async)
				})
			}
		}
	}
}
func benchmarkStreamBatch(b *testing.B, ctx context.Context, exec *compute.Execution, n, batch int, async bool) {
	buf, err := exec.Allocate(ctx, n*8)
	benchmarkCheck(b, err)
	defer buf.Close()
	v, err := view.NewBufferVector[float64](buf, n)
	benchmarkCheck(b, err)
	data := make([]float64, n)
	for i := range data {
		data[i] = 1
	}
	benchmarkCheck(b, transfer.Upload(ctx, v, data))
	benchmarkCheck(b, vector.Scale64(ctx, exec, v, 1))
	var s *compute.Stream
	if async {
		s, err = exec.NewStream(ctx)
		benchmarkCheck(b, err)
		defer s.Close()
		benchmarkCheck(b, vector.ScaleAsync64(ctx, s, v, 1))
		benchmarkCheck(b, s.Synchronize(ctx))
	}
	b.ReportAllocs()
	b.SetBytes(int64(n) * 16 * int64(batch))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for j := 0; j < batch; j++ {
			if async {
				benchmarkCheck(b, vector.ScaleAsync64(ctx, s, v, 1))
			} else {
				benchmarkCheck(b, vector.Scale64(ctx, exec, v, 1))
			}
		}
		if async {
			benchmarkCheck(b, s.Synchronize(ctx))
		}
	}
	b.StopTimer()
	benchmarkCheck(b, transfer.Download(ctx, data, v))
	for _, x := range data {
		if x != 1 {
			b.Fatalf("invalid result %v", x)
		}
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batch), "ns/kernel")
}
