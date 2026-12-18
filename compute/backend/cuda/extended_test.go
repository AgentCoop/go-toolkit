package cuda

import (
	"context"
	"fmt"
	"math"
	"os"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func TestExtendedVectorBackends(t *testing.T) {
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	check(t, err)
	defer rt.Close()
	devices, err := rt.Devices(ctx)
	check(t, err)
	d, err := rt.Open(ctx, devices[0].ID)
	check(t, err)
	e, err := rt.Execution(d)
	check(t, err)
	t.Run("CPU32", func(t *testing.T) { exerciseExtended(t, e, vector.Float32(), false) })
	t.Run("CPU64", func(t *testing.T) { exerciseExtended(t, e, vector.Float64(), false) })
	t.Run("CUDA", func(t *testing.T) {
		_, e, _ := setupNativeCUDA(t)
		t.Run("FP32", func(t *testing.T) { exerciseExtended(t, e, vector.Float32(), true) })
		t.Run("FP64", func(t *testing.T) { exerciseExtended(t, e, vector.Float64(), true) })
	})
}

func exerciseExtended[T realNumber](t *testing.T, e *compute.Execution, o vector.Operations[T], gpu bool) {
	ctx := context.Background()
	makeV := func(data []T) (view.Vector[T], []T) {
		if !gpu {
			v, err := view.NewVector(e.Device(), data)
			check(t, err)
			return v, data
		}
		b, v := allocVector[T](t, e, len(data))
		t.Cleanup(func() { check(t, b.Close()) })
		check(t, transfer.Upload(ctx, v, data))
		return v, data
	}
	x, xd := makeV([]T{1, 2, 3})
	y, yd := makeV([]T{3, 4, 5})
	alpha, _ := makeV([]T{2})
	out, od := makeV([]T{0})
	compare := func(v view.Vector[T], d, w []T) {
		t.Helper()
		if gpu {
			check(t, transfer.Download(ctx, d, v))
		}
		assertHardwareVector(t, d, w, "extended")
	}
	check(t, o.Fill(ctx, e, y, 4))
	compare(y, yd, []T{4, 4, 4})
	check(t, o.AXPBY(ctx, e, y, x, 2, 3))
	compare(y, yd, []T{14, 16, 18})
	check(t, o.Add(ctx, e, y, x))
	check(t, o.Sub(ctx, e, y, x))
	check(t, o.Mul(ctx, e, y, x))
	check(t, o.Div(ctx, e, y, x))
	compare(y, yd, []T{14, 16, 18})
	check(t, o.Swap(ctx, e, y, x))
	compare(y, yd, []T{1, 2, 3})
	compare(x, xd, []T{14, 16, 18})
	sum, err := o.Sum(ctx, e, x)
	check(t, err)
	if sum != 48 {
		t.Fatal(sum)
	}
	s, err := e.NewStream(ctx)
	check(t, err)
	defer s.Close()
	check(t, o.AXPYByScalarAsync(ctx, s, y, x, alpha))
	check(t, o.SumAsync(ctx, s, y, out))
	check(t, s.Synchronize(ctx))
	compare(y, yd, []T{29, 34, 39})
	compare(out, od, []T{102})
	// Strided reverse and an exact alias are supported by the same kernels.
	r, err := y.Reverse()
	check(t, err)
	check(t, o.FillAsync(ctx, s, r, 2))
	check(t, o.MulAsync(ctx, s, y, y))
	check(t, s.Synchronize(ctx))
	compare(y, yd, []T{4, 4, 4})
}

func TestCUDAMemoryPools(t *testing.T) {
	ctx := context.Background()
	p, err := NewWithMemoryOptions(MemoryOptions{DeviceCacheBytes: 4096, PinnedCacheBytes: 4096, MaxPendingTransferBytes: 32, MaxPendingTransfers: 2})
	check(t, err)
	_, e, _ := setupCUDA(t, p, os.Getenv("CUDA_REQUIRE_GPU") == "1")
	b, v := allocVector[float64](t, e, 4)
	s, err := e.NewStream(ctx)
	check(t, err)
	defer s.Close()
	for i := 0; i < 20; i++ {
		check(t, transfer.UploadAsync(ctx, s, v, []float64{float64(i), 2, 3, 4}))
	}
	check(t, s.Synchronize(ctx))
	stats, err := e.MemoryStats(ctx)
	check(t, err)
	if stats.PinnedInUse != 0 || stats.PinnedCached > 4096 || stats.DeviceInUse != 32 {
		t.Fatal(stats)
	}
	got := make([]float64, 4)
	check(t, transfer.Download(ctx, got, v))
	if got[0] != 19 || math.IsNaN(got[0]) {
		t.Fatal(got)
	}
	check(t, b.Close())
	stats, err = e.MemoryStats(ctx)
	check(t, err)
	if stats.DeviceCached != 32 || stats.DeviceInUse != 0 {
		t.Fatal(stats)
	}
	b2, err := e.Allocate(ctx, 32)
	check(t, err)
	defer b2.Close()
	stats, err = e.MemoryStats(ctx)
	check(t, err)
	if stats.DeviceCached != 0 || stats.DeviceInUse != 32 {
		t.Fatal(stats)
	}
	check(t, e.TrimMemory(ctx))
	stats, err = e.MemoryStats(ctx)
	check(t, err)
	if stats.PinnedCached != 0 || stats.DeviceInUse != 32 {
		t.Fatal(stats)
	}
}

func TestHardwareExtrema(t *testing.T) {
	for _, p := range []*Provider{New(), NewPortable()} {
		t.Run(fmt.Sprint(p.portableOnly), func(t *testing.T) {
			_, e, _ := setupCUDA(t, p, os.Getenv("CUDA_REQUIRE_GPU") == "1")
			ctx := context.Background()
			n := 4099
			data := make([]float64, n)
			for i := range data {
				data[i] = float64(i%13 - 6)
			}
			data[3], data[3000] = -50, -50
			data[7], data[4000] = 50, 50
			b, x := allocVector[float64](t, e, n)
			defer b.Close()
			check(t, transfer.Upload(ctx, x, data))
			o := vector.Float64()
			mn, err := o.Min(ctx, e, x)
			check(t, err)
			mx, err := o.Max(ctx, e, x)
			check(t, err)
			mi, err := o.ArgMin(ctx, e, x)
			check(t, err)
			ma, err := o.ArgMax(ctx, e, x)
			check(t, err)
			if mn != -50 || mx != 50 || mi != 3 || ma != 7 {
				t.Fatalf("%v %v %v %v", mn, mx, mi, ma)
			}
			r, err := x.Reverse()
			check(t, err)
			mi, err = o.ArgMin(ctx, e, r)
			check(t, err)
			if mi != n-1-3000 {
				t.Fatal(mi)
			}
			data[2000], data[1000] = math.NaN(), math.NaN()
			check(t, transfer.Upload(ctx, x, data))
			mn, err = o.Min(ctx, e, x)
			check(t, err)
			ma, err = o.ArgMax(ctx, e, x)
			check(t, err)
			if !math.IsNaN(mn) || ma != 1000 {
				t.Fatalf("NaN %v %v", mn, ma)
			}
		})
	}
}
