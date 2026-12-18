package main

import (
	"context"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cuda"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func main() {
	ctx := context.Background()
	rt := must(compute.New(ctx,
		compute.Options{}.WithBackend(cuda.New()),
		compute.Options{}.WithKernels(cuda.Kernels()),
	))
	defer func() { check(rt.Close()) }()

	// Ordinal 0 is an explicit choice; discover/select other GPUs as needed.
	dev := must(rt.Open(ctx, device.ID{Kind: device.KindCUDA, Driver: "nvidia"}))
	exec := must(rt.Execution(dev))

	xb := must(exec.Allocate(ctx, 3*8))
	defer func() { check(xb.Close()) }()
	yb := must(exec.Allocate(ctx, 3*8))
	defer func() { check(yb.Close()) }()

	x := must(view.NewBufferVector[float64](xb, 3))
	y := must(view.NewBufferVector[float64](yb, 3))
	check(transfer.Upload(ctx, x, []float64{1, 2, 3}))
	check(transfer.Upload(ctx, y, []float64{10, 20, 30}))

	ops := vector.Float64()
	check(ops.AXPY(ctx, exec, y, x, 2))
	dot := must(ops.Dot(ctx, exec, x, y))

	result := make([]float64, 3)
	check(transfer.Download(ctx, result, y))
	fmt.Println(result, dot) // [12 24 36] 168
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
