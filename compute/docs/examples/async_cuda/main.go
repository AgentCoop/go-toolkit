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
	db := must(exec.Allocate(ctx, 8))
	defer func() { check(db.Close()) }()

	x := must(view.NewBufferVector[float64](xb, 3))
	y := must(view.NewBufferVector[float64](yb, 3))
	dot := must(view.NewBufferVector[float64](db, 1))

	a := must(exec.NewStream(ctx))
	defer func() { check(a.Close()) }()
	b := must(exec.NewStream(ctx))
	defer func() { check(b.Close()) }()

	ops := vector.Float64()
	check(transfer.UploadAsync(ctx, a, x, []float64{1, 2, 3}))
	check(transfer.UploadAsync(ctx, a, y, []float64{10, 20, 30}))
	check(ops.AXPYAsync(ctx, a, y, x, 2))
	check(ops.DotAsync(ctx, a, x, y, dot))

	// Dot remains in device memory. Stream B depends on stream A.
	ready := must(a.Record(ctx))
	defer func() { check(ready.Close()) }()
	check(b.WaitEvent(ctx, ready))
	check(ops.ScaleByScalarAsync(ctx, b, y, dot))

	result := make([]float64, 3)
	check(transfer.DownloadAsync(ctx, b, result, y))
	check(b.Synchronize(ctx)) // Publish the host result before reading it.
	fmt.Println(result)       // [2016 4032 6048]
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
