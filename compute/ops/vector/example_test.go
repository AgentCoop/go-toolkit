package vector_test

import (
	"context"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func ExampleAXPY64() {
	ctx := context.Background()
	rt := must(compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels())))
	defer rt.Close()
	dev := must(rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"}))
	exec := must(rt.Execution(dev))
	x := must(view.NewVector(dev, []float64{1, 2, 3}))
	data := []float64{10, 20, 30}
	y := must(view.NewVector(dev, data))
	if err := vector.AXPY64(ctx, exec, y, x, 2); err != nil {
		panic(err)
	}
	fmt.Println(data)
	fmt.Println(must(vector.Dot64(ctx, exec, x, y)))
	// Output:
	// [12 24 36]
	// 168
}
