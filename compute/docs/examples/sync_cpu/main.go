package main

import (
	"context"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func main() {
	ctx := context.Background()
	rt := must(compute.New(ctx,
		compute.Options{}.WithBackend(cpu.New()),
		compute.Options{}.WithKernels(cpu.Kernels()),
	))
	defer func() { check(rt.Close()) }()

	dev := must(rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"}))
	exec := must(rt.Execution(dev))

	x := must(view.NewVector(dev, []float64{1, 2, 3}))
	data := []float64{10, 20, 30}
	y := must(view.NewVector(dev, data))

	// Synchronous: completed when AXPY returns.
	ops := vector.Float64()
	check(ops.AXPY(ctx, exec, y, x, 2))
	dot := must(ops.Dot(ctx, exec, x, y))
	fmt.Println(data, dot) // [12 24 36] 168

	// Asynchronous: use the same operands on an explicitly opened queue.
	s := must(exec.NewStream(ctx))
	defer func() { check(s.Close()) }()

	check(ops.ScaleAsync(ctx, s, y, 0.5))
	check(ops.AXPYAsync(ctx, s, y, x, 1))
	check(s.Synchronize(ctx))
	fmt.Println(data) // [7 14 21]
}

func must[T any](value T, err error) T {
	check(err)
	return value
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}
