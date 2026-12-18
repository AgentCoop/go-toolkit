package cpu_test

import (
	"context"
	"math"
	"runtime"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func TestParallelVectorWrites(t *testing.T) {
	// Exercise the parallel path even on CI machines with a small default.
	previous := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(previous)
	t.Run("FP32", func(t *testing.T) { testParallelWrites(t, vector.Float32()) })
	t.Run("FP64", func(t *testing.T) { testParallelWrites(t, vector.Float64()) })
	t.Run("Complex64", func(t *testing.T) { testParallelWrites(t, vector.Complex64()) })
	t.Run("Complex128", func(t *testing.T) { testParallelWrites(t, vector.Complex128()) })
}

func testParallelWrites[T vector.Number](t *testing.T, ops vector.Operations[T]) {
	ctx := context.Background()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()),
		compute.Options{}.WithKernels(cpu.KernelsWithWorkers(4)))
	check(err)
	defer func() { check(rt.Close()) }()
	dev, err := rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"})
	check(err)
	exec, err := rt.Execution(dev)
	check(err)

	// Uneven partition, reversible input, nonunit output stride and holes.
	const n = 4*32768 + 7
	pattern := [...]T{-3, -2, -1, 0, 1, 2, 3}
	source := make([]T, n)
	target := make([]T, n*2)
	for i := range source {
		source[i] = pattern[i%len(pattern)]
		target[2*i] = pattern[(i+2)%len(pattern)]
		target[2*i+1] = T(999)
	}
	x, err := view.NewVector(dev, source)
	check(err)
	y, err := view.NewStridedVector(dev, target, 0, n, 2)
	check(err)
	reverse, err := x.Reverse()
	check(err)
	check(ops.AXPY(ctx, exec, y, reverse, T(2)))
	check(ops.Scale(ctx, exec, y, T(3)))
	// Exact alias is legal and each logical element belongs to one worker.
	check(ops.AXPY(ctx, exec, y, y, T(1)))
	for i := range source {
		expected := (pattern[(i+2)%len(pattern)] + 2*source[n-1-i]) * 6
		if target[2*i] != expected || target[2*i+1] != T(999) {
			t.Fatalf("strided write at %d: %v, %v; want %v, 999", i, target[2*i], target[2*i+1], expected)
		}
	}
	check(ops.Copy(ctx, exec, y, reverse))
	for i := range source {
		if target[2*i] != source[n-1-i] || target[2*i+1] != T(999) || source[i] != pattern[i%len(pattern)] {
			t.Fatalf("copy or unrelated element modified at %d", i)
		}
	}
}

func TestInvalidWorkerLimit(t *testing.T) {
	rt, err := compute.New(context.Background(), compute.Options{}.WithBackend(cpu.New()),
		compute.Options{}.WithKernels(cpu.KernelsWithWorkers(-1)))
	if err == nil {
		rt.Close()
		t.Fatal("expected invalid worker limit error")
	}
}

func TestParallelReductions(t *testing.T) {
	previous := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(previous)
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.KernelsWithWorkers(4)))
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
	n := 4*32768 + 7
	data := make([]float64, n)
	other := make([]float64, n)
	for i := range data {
		data[i] = float64(i%7 - 3)
		other[i] = float64(i%5 - 2)
	}
	var dot, norm1, squares float64
	for i, v := range data {
		dot += v * other[i]
		norm1 += math.Abs(v)
		squares += v * v
	}
	x, err := view.NewVector(d, data)
	if err != nil {
		t.Fatal(err)
	}
	y, err := view.NewVector(d, other)
	if err != nil {
		t.Fatal(err)
	}
	o := vector.Float64()
	got, err := o.Dot(ctx, e, x, y)
	if err != nil || got != dot {
		t.Fatalf("dot %v %v", got, err)
	}
	got, err = o.Norm1(ctx, e, x)
	if err != nil || got != norm1 {
		t.Fatalf("norm1 %v %v", got, err)
	}
	got, err = o.Norm2(ctx, e, x)
	if err != nil || math.Abs(got-math.Sqrt(squares)) > 1e-8 {
		t.Fatalf("norm2 %v %v", got, err)
	}
	data[0] = math.Inf(1)
	data[n-1] = math.NaN()
	got, err = o.Norm2(ctx, e, x)
	if err != nil || !math.IsNaN(got) {
		t.Fatalf("NaN precedence %v %v", got, err)
	}
	data[0] = math.MaxFloat64
	data[n-1] = 0
	for i := 1; i < n; i++ {
		data[i] = 0
	}
	got, err = o.Norm2(ctx, e, x)
	if err != nil || got != math.MaxFloat64 {
		t.Fatalf("scaled merge %v %v", got, err)
	}
}
