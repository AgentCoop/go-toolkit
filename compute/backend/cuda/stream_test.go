package cuda

import (
	"context"
	"go-toolkit/compute"
	"math"
	"os"
	"testing"
	"time"

	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
)

func TestCUDAHardwareStreams(t *testing.T) {
	_, exec, info := setupNativeCUDA(t)
	if !info.HasFeature(vectorPTX) {
		t.Skip("portable vector PTX not supported")
	}
	t.Log(info.Name)
	t.Run("FP32", func(t *testing.T) { exerciseStreams(t, exec, vector.Float32()) })
	t.Run("FP64", func(t *testing.T) { exerciseStreams(t, exec, vector.Float64()) })
}

func exerciseStreams[T realNumber](t *testing.T, exec *compute.Execution, ops vector.Operations[T]) {
	t.Helper()
	ctx := context.Background()
	const n = 4099
	xb, x := allocVector[T](t, exec, n)
	defer xb.Close()
	yb, y := allocVector[T](t, exec, n)
	defer yb.Close()
	a, err := exec.NewStream(ctx)
	check(t, err)
	defer a.Close()
	b, err := exec.NewStream(ctx)
	check(t, err)
	defer b.Close()
	input := make([]T, n)
	for i := range input {
		input[i] = T(i % 127)
	}
	check(t, transfer.Upload(ctx, x, input))
	check(t, ops.ScaleAsync(ctx, a, x, 2))
	event, err := a.Record(ctx)
	check(t, err)
	check(t, b.WaitEvent(ctx, event))
	check(t, event.Close()) // CUDA must retain the recorded dependency.
	reverse, err := x.Reverse()
	check(t, err)
	check(t, ops.CopyAsync(ctx, b, y, reverse))
	check(t, ops.ScaleAsync(ctx, b, y, 3))
	check(t, ops.AXPYAsync(ctx, b, y, reverse, 1))
	check(t, b.Synchronize(ctx))
	got, want := make([]T, n), make([]T, n)
	check(t, transfer.Download(ctx, got, y))
	for i := range want {
		want[i] = 4 * input[n-1-i] * 2
	}
	assertHardwareVector(t, got, want, "cross-stream vector sequence")
	// Explicit early free must drain submitted operations, not invalidate
	// device pointers still held by a queued kernel.
	check(t, ops.ScaleAsync(ctx, a, x, 2))
	check(t, xb.Close())
	check(t, a.Close())
	check(t, b.Close())
}

func TestCUDAHardwareAsyncTransfers(t *testing.T) {
	_, exec, info := setupNativeCUDA(t)
	if !info.HasFeature(vectorPTX) {
		t.Skip("portable vector PTX not supported")
	}
	ctx := context.Background()
	buf, x := allocVector[float64](t, exec, 4)
	defer buf.Close()
	s, err := exec.NewStream(ctx)
	check(t, err)
	defer s.Close()
	host := []float64{1, 2, 3, 4}
	check(t, transfer.UploadAsync(ctx, s, x, host))
	for i := range host {
		host[i] = 1000
	}
	check(t, vector.ScaleAsync64(ctx, s, x, 2))
	got := make([]float64, 4)
	check(t, transfer.DownloadAsync(ctx, s, got, x))
	marker, err := s.Record(ctx)
	check(t, err)
	check(t, marker.Close()) // closing an event must not discard pending staging
	check(t, s.Synchronize(ctx))
	assertHardwareVector(t, got, []float64{2, 4, 6, 8}, "async staging")

	// Record a new event after the download; its Ready/Wait must publish
	// the host result, and a later stream close must not copy it again.
	check(t, vector.ScaleAsync64(ctx, s, x, 3))
	check(t, transfer.DownloadAsync(ctx, s, got, x))
	marker, err = s.Record(ctx)
	check(t, err)
	defer marker.Close()
	wait, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	check(t, marker.Wait(wait))
	assertHardwareVector(t, got, []float64{6, 12, 18, 24}, "event staging")
	got[0] = -1
	check(t, s.Close())
	if got[0] != -1 {
		t.Fatal("completed download was published twice")
	}
}

func TestCUDAHardwareStreamRuntimeDrain(t *testing.T) {
	rt, exec, info := setupNativeCUDA(t)
	if !info.HasFeature(vectorPTX) {
		t.Skip("portable vector PTX not supported")
	}
	ctx := context.Background()
	_, x := allocVector[float32](t, exec, 4)
	s, err := exec.NewStream(ctx)
	check(t, err)
	check(t, transfer.UploadAsync(ctx, s, x, []float32{1, 2, 3, 4}))
	check(t, vector.Float32().ScaleAsync(ctx, s, x, 5))
	got := make([]float32, 4)
	check(t, transfer.DownloadAsync(ctx, s, got, x))
	// Deliberately leave both queue and marker open.
	_, err = s.Record(ctx)
	check(t, err)
	check(t, rt.Close())
	assertHardwareVector(t, got, []float32{5, 10, 15, 20}, "runtime drain")
}

func TestCUDAHardwareAsyncReductions(t *testing.T) {
	for _, portable := range []bool{false, true} {
		name := "Auto"
		provider := New()
		if portable {
			name = "Portable"
			provider = NewPortable()
		}
		t.Run(name, func(t *testing.T) {
			_, exec, info := setupCUDA(t, provider, os.Getenv("CUDA_REQUIRE_GPU") == "1")
			if !info.HasFeature(vectorPTX) {
				t.Skip("portable vector PTX not supported")
			}
			t.Run("FP32", func(t *testing.T) { exerciseScalarStream(t, exec, vector.Float32()) })
			t.Run("FP64", func(t *testing.T) { exerciseScalarStream(t, exec, vector.Float64()) })
			t.Run("Norm2Extremes", func(t *testing.T) { exerciseAsyncNorm2(t, exec) })
		})
	}
}
func exerciseScalarStream[T realNumber](t *testing.T, exec *compute.Execution, ops vector.Operations[T]) {
	ctx := context.Background()
	const n = 4099
	xb, x := allocVector[T](t, exec, n)
	defer xb.Close()
	yb, y := allocVector[T](t, exec, n)
	defer yb.Close()
	db, dot := allocVector[T](t, exec, 1)
	defer db.Close()
	nb, norms := allocVector[float64](t, exec, 3)
	defer nb.Close()
	l1, err := norms.Slice(0, 1)
	check(t, err)
	l2, err := norms.Slice(1, 2)
	check(t, err)
	li, err := norms.Slice(2, 3)
	check(t, err)
	a, err := exec.NewStream(ctx)
	check(t, err)
	defer a.Close()
	b, err := exec.NewStream(ctx)
	check(t, err)
	defer b.Close()
	data := make([]T, n)
	for i := range data {
		data[i] = 1
	}
	check(t, transfer.UploadAsync(ctx, a, x, data))
	check(t, transfer.UploadAsync(ctx, b, y, data))
	// Independent reductions on distinct per-stream workspaces.
	check(t, ops.Norm2Async(ctx, a, x, l2))
	check(t, ops.Norm1Async(ctx, b, y, l1))
	check(t, ops.NormInfAsync(ctx, b, y, li))
	check(t, ops.DotAsync(ctx, a, x, x, dot))
	e, err := a.Record(ctx)
	check(t, err)
	defer e.Close()
	check(t, b.WaitEvent(ctx, e))
	check(t, ops.ScaleByScalarAsync(ctx, b, y, dot))
	got := make([]T, n)
	scalar := make([]float64, 3)
	check(t, transfer.DownloadAsync(ctx, b, got, y))
	check(t, transfer.DownloadAsync(ctx, b, scalar, norms))
	check(t, b.Synchronize(ctx))
	for i, v := range got {
		if v != T(n) {
			t.Fatalf("scaled element %d: %v", i, v)
		}
	}
	assertReductionNear(t, scalar[0], n)
	assertReductionNear(t, scalar[1], math.Sqrt(n))
	assertReductionNear(t, scalar[2], 1)
	// An empty reduction writes its identity, not stale scratch.
	empty, err := x.Slice(0, 0)
	check(t, err)
	check(t, ops.DotConjAsync(ctx, a, empty, empty, dot))
	check(t, ops.Norm2Async(ctx, a, empty, l2))
	check(t, a.Synchronize(ctx))
	one := make([]T, 1)
	check(t, transfer.Download(ctx, one, dot))
	if one[0] != 0 {
		t.Fatal(one)
	}
	zero := make([]float64, 1)
	check(t, transfer.Download(ctx, zero, l2))
	if zero[0] != 0 {
		t.Fatal(zero)
	}
}
func exerciseAsyncNorm2(t *testing.T, exec *compute.Execution) {
	ctx := context.Background()
	xb, x := allocVector[float64](t, exec, 2)
	defer xb.Close()
	ob, out := allocVector[float64](t, exec, 1)
	defer ob.Close()
	s, err := exec.NewStream(ctx)
	check(t, err)
	defer s.Close()
	cases := [][]float64{{3, 4}, {0, 0}, {math.NaN(), math.Inf(1)}, {math.Inf(1), 5}, {math.MaxFloat64 / 2, math.MaxFloat64 / 2}, {math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64}}
	for _, v := range cases {
		check(t, transfer.UploadAsync(ctx, s, x, v))
		check(t, vector.Float64().Norm2Async(ctx, s, x, out))
		got := make([]float64, 1)
		check(t, transfer.DownloadAsync(ctx, s, got, out))
		check(t, s.Synchronize(ctx))
		// Norms propagate NaN even if an infinity is present.
		want := math.Hypot(v[0], v[1])
		if math.IsNaN(v[0]) || math.IsNaN(v[1]) {
			want = math.NaN()
		}
		if math.IsNaN(want) {
			if !math.IsNaN(got[0]) {
				t.Fatalf("%v: %v", v, got)
			}
			continue
		}
		if math.IsInf(want, 1) {
			if !math.IsInf(got[0], 1) {
				t.Fatalf("%v: %v", v, got)
			}
			continue
		}
		if want == 0 || want < 1e-300 {
			if got[0] != want {
				t.Fatalf("%v: got %g want %g", v, got[0], want)
			}
			continue
		}
		if math.Abs(got[0]/want-1) > 1e-14 {
			t.Fatalf("%v: got %g want %g", v, got[0], want)
		}
	}
}
