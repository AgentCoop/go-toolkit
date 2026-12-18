package cuda

import (
	"context"
	"errors"
	"fmt"
	"math"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// exerciseReductions is shared by fake and real hardware tests. The larger
// size crosses the capped reduction grid, exercising grid-stride iteration.
func exerciseReductions[T realNumber](t *testing.T, exec *compute.Execution, ops vector.Operations[T]) {
	t.Helper()
	for _, n := range []int{0, 1, 255, 256, 257, 4099, reductionThreads*maxReductionBlocks + 17} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			ctx := context.Background()
			xb, x := allocVector[T](t, exec, n)
			defer xb.Close()
			yb, y := allocVector[T](t, exec, n)
			defer yb.Close()
			src, dst := make([]T, n), make([]T, n)
			var norm1, normSquared, normInf float64
			for i := range src {
				src[i] = T(i%7 - 3)
				dst[i] = T(i%5 - 2)
				v := math.Abs(float64(src[i]))
				norm1 += v
				normSquared += v * v
				normInf = max(normInf, v)
			}
			check(t, transfer.Upload(ctx, x, src))
			check(t, transfer.Upload(ctx, y, dst))
			reverse, err := y.Reverse()
			check(t, err)
			var dot T
			for i := range src {
				dot += src[i] * dst[n-1-i]
			}
			got, err := ops.Dot(ctx, exec, x, reverse)
			check(t, err)
			if got != dot {
				t.Fatalf("Dot got %v want %v", got, dot)
			}
			conj, err := ops.DotConj(ctx, exec, x, reverse)
			check(t, err)
			if conj != got {
				t.Fatalf("DotConj got %v want %v", conj, got)
			}
			// Repeat exactly, including the grid-stride case.
			again, err := ops.Dot(ctx, exec, x, reverse)
			check(t, err)
			if got != again {
				t.Fatal("non-deterministic dot")
			}
			xReverse, err := x.Reverse()
			check(t, err)
			value, err := ops.Norm1(ctx, exec, xReverse)
			check(t, err)
			assertReductionNear(t, value, norm1)
			value, err = ops.Norm2(ctx, exec, xReverse)
			check(t, err)
			assertReductionNear(t, value, math.Sqrt(normSquared))
			value, err = ops.NormInf(ctx, exec, xReverse)
			check(t, err)
			assertReductionNear(t, value, normInf)
			if n > 0 {
				// Both read inputs may have zero stride and overlap.
				d, err := descriptor.NewStrided(view.DTypeOf[T](), descriptor.Shape{n}, []int{0})
				check(t, err)
				dense, err := view.FromBuffer[T](xb, 0, d)
				check(t, err)
				broadcast, err := dense.AsVector()
				check(t, err)
				got, err = ops.Dot(ctx, exec, broadcast, broadcast)
				check(t, err)
				if got != T(n)*src[0]*src[0] {
					t.Fatalf("broadcast dot: %v", got)
				}
				value, err = ops.Norm2(ctx, exec, broadcast)
				check(t, err)
				assertReductionNear(t, value, math.Abs(float64(src[0]))*math.Sqrt(float64(n)))
			}
			out := make([]T, n)
			check(t, transfer.Download(ctx, out, x))
			for i := range src {
				if out[i] != src[i] {
					t.Fatal("reduction mutated its input")
				}
			}
		})
	}
}

// exerciseStridedReduction verifies a nonunit positive input stride and a
// nonunit negative stride with offsets into the same allocation.
func exerciseStridedReduction(t *testing.T, exec *compute.Execution) {
	t.Helper()
	ctx := context.Background()
	const n = 1025
	b, v := allocVector[float64](t, exec, 2*n)
	defer b.Close()
	data := make([]float64, 2*n)
	for i := 0; i < n; i++ {
		data[2*i] = float64(i%7 - 3)
		data[2*i+1] = 1e100
	}
	check(t, transfer.Upload(ctx, v, data))
	x, err := v.SliceStep(0, 2*n, 2)
	check(t, err)
	y, err := x.Reverse()
	check(t, err)
	var want, absSum float64
	for i := 0; i < n; i++ {
		want += data[2*i] * data[2*(n-1-i)]
		absSum += math.Abs(data[2*i])
	}
	got, err := vector.Float64().Dot(ctx, exec, x, y)
	check(t, err)
	assertReductionNear(t, got, want)
	got, err = vector.Float64().Norm1(ctx, exec, x)
	check(t, err)
	assertReductionNear(t, got, absSum)
}

func assertReductionNear(t *testing.T, got, want float64) {
	t.Helper()
	if math.IsNaN(want) {
		if !math.IsNaN(got) {
			t.Fatalf("got %g, want NaN", got)
		}
		return
	}
	if got == want {
		return
	}
	if math.IsNaN(got) || math.IsInf(got, 0) || math.IsInf(want, 0) || want == 0 || math.Abs(got/want-1) > 2e-12 {
		t.Fatalf("got %.17g, want %.17g", got, want)
	}
}

func exerciseReductionExtremes[T realNumber](t *testing.T, exec *compute.Execution, ops vector.Operations[T], large, small float64) {
	t.Helper()
	ctx := context.Background()
	// Put Inf/NaN in different blocks to test propagation by the merge.
	const n = 513
	b, v := allocVector[T](t, exec, n)
	defer b.Close()
	for _, tc := range []struct {
		name string
		a, b float64
	}{
		{"large", large, large},
		{"small", small, small},
		{"mixed", large, small},
		{"Inf", math.Inf(-1), 42},
		{"NaNWithInf", math.NaN(), math.Inf(1)},
		{"InfWithNaN", math.Inf(1), math.NaN()},
		{"zero", 0, math.Copysign(0, -1)},
		{"FP32Widened", 1 << 24, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data := make([]T, n)
			data[0], data[n-1] = T(tc.a), T(tc.b)
			a, b := math.Abs(float64(data[0])), math.Abs(float64(data[n-1]))
			check(t, transfer.Upload(ctx, v, data))
			norm1, err := ops.Norm1(ctx, exec, v)
			check(t, err)
			assertReductionNear(t, norm1, a+b)
			norm2, err := ops.Norm2(ctx, exec, v)
			check(t, err)
			want2 := math.Hypot(a, b)
			if math.IsNaN(a) || math.IsNaN(b) {
				want2 = math.NaN()
			}
			assertReductionNear(t, norm2, want2)
			normInf, err := ops.NormInf(ctx, exec, v)
			check(t, err)
			wantInf := max(a, b)
			if math.IsNaN(a) || math.IsNaN(b) {
				wantInf = math.NaN()
			}
			assertReductionNear(t, normInf, wantInf)
		})
	}
}

func TestReductionSimulated(t *testing.T) {
	f := &fakeDriver{major: 8, minor: 6}
	rt, exec, _ := setupFakeCUDA(t, f)
	t.Run("FP32", func(t *testing.T) {
		exerciseReductions(t, exec, vector.Float32())
		exerciseReductionExtremes(t, exec, vector.Float32(), math.MaxFloat32, float64(math.SmallestNonzeroFloat32))
	})
	t.Run("FP64", func(t *testing.T) {
		exerciseReductions(t, exec, vector.Float64())
		exerciseReductionExtremes(t, exec, vector.Float64(), math.MaxFloat64/2, math.SmallestNonzeroFloat64)
	})
	exerciseStridedReduction(t, exec)
	if f.modules != 1 {
		t.Fatalf("expected one cached reduction module, got %d", f.modules)
	}
	for _, allocs := range f.allocs {
		if len(allocs) != 1 {
			t.Fatalf("expected only private workspace, got %d allocations", len(allocs))
		}
		for _, raw := range allocs {
			if len(raw) != reductionWorkspaceBytes {
				t.Fatalf("wrong workspace size: %d", len(raw))
			}
		}
	}
	capped := false
	for _, a := range f.reductionArgs {
		if a.blocks == maxReductionBlocks && a.n > maxReductionBlocks*reductionThreads {
			capped = true
		}
	}
	if !capped {
		t.Fatal("grid cap not exercised")
	}
	check(t, rt.Close())
	if len(f.allocs) != 0 {
		t.Fatal("reduction workspace leaked")
	}
}

func TestReductionFailureAndEmpty(t *testing.T) {
	ctx := context.Background()
	f := &fakeDriver{major: 6, minor: 1}
	_, exec, _ := setupFakeCUDA(t, f)
	eb, empty := allocVector[float64](t, exec, 0)
	defer eb.Close()
	got, err := vector.Float64().Norm2(ctx, exec, empty)
	check(t, err)
	if got != 0 || f.modules != 0 || f.reductionLaunches != 0 {
		t.Fatal("empty reduction touched native module")
	}
	b, v := allocVector[float64](t, exec, 257)
	defer b.Close()
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := vector.Float64().Norm1(cancelled, exec, v); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	f.moduleErr = errors.New("fake reduction JIT failure")
	if _, err := vector.Float64().Norm1(ctx, exec, v); !errors.Is(err, f.moduleErr) {
		t.Fatal(err)
	}
	if f.reductionLaunches != 0 {
		t.Fatal("launched after module error")
	}
	f.moduleErr = nil
	f.reductionErr = errors.New("fake reduction launch failure")
	got, err = vector.Float64().Norm2(ctx, exec, v)
	if !errors.Is(err, f.reductionErr) || got != 0 || f.reductionLaunches != 1 {
		t.Fatalf("unexpected result after launch failure: %v %v %d", got, err, f.reductionLaunches)
	}
	f.reductionErr = nil
	check(t, transfer.Upload(ctx, v, make([]float64, 257)))
	got, err = vector.Float64().Norm2(ctx, exec, v)
	check(t, err)
	if got != 0 {
		t.Fatal(got)
	}
}

// Several callers sharing one context must never race over its private
// partial-result workspace (including multi-stage Norm2).
func TestConcurrentReductions(t *testing.T) {
	ctx := context.Background()
	f := &fakeDriver{major: 8, minor: 6}
	_, exec, _ := setupFakeCUDA(t, f)
	const n = 4099
	type result struct {
		got, want float64
		err       error
	}
	results := make(chan result, 4)
	for worker := 1; worker <= 4; worker++ {
		b, v := allocVector[float64](t, exec, n)
		t.Cleanup(func() { check(t, b.Close()) })
		data := make([]float64, n)
		for i := range data {
			data[i] = float64(worker)
		}
		check(t, transfer.Upload(ctx, v, data))
		go func(worker int, v view.Vector[float64]) {
			got, err := vector.Float64().Norm2(ctx, exec, v)
			results <- result{got, math.Sqrt(n) * float64(worker), err}
		}(worker, v)
	}
	for i := 0; i < 4; i++ {
		r := <-results
		check(t, r.err)
		assertReductionNear(t, r.got, r.want)
	}
	if f.modules != 1 {
		t.Fatalf("concurrent module load count: %d", f.modules)
	}
}
