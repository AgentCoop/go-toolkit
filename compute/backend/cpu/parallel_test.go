package cpu_test

import (
	"context"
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
