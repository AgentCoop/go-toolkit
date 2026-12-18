package compute_test

import (
	"context"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
)

func ExampleExecution_Run() {
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()))
	if err != nil {
		panic(err)
	}
	defer rt.Close()

	dev, err := rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"})
	if err != nil {
		panic(err)
	}
	exec, err := rt.Execution(dev)
	if err != nil {
		panic(err)
	}

	// Until typed operator dispatch exists, pass a synchronous Go kernel.
	x := []float64{1, 2, 3}
	y := []float64{10, 20, 30}
	err = exec.Run(ctx, func(_ context.Context, _ compute.KernelContext) error {
		for i := range y {
			y[i] += 2 * x[i]
		}
		return nil
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(dev.ID())
	fmt.Println(y)
	// Output:
	// cpu/go:0
	// [12 24 36]
}
