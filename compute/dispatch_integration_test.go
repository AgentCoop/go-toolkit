package compute_test

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
)

type axpyKernel func(context.Context, compute.KernelContext, []float64, []float64, float64) error

var axpyOp = dispatch.Define[axpyKernel]("example.axpy.f64")
var axpyKey = dispatch.Key{Device: device.KindCPU, DType: descriptor.Float64, Layout: descriptor.Strided}

func exampleKernels() backend.KernelProvider {
	return backend.KernelProviderFunc(func(reg *dispatch.Registry) error {
		return dispatch.Register(reg, axpyOp, axpyKey, dispatch.Candidate[axpyKernel]{
			ID: "go", Driver: "go", Deterministic: true,
			Kernel: func(_ context.Context, _ compute.KernelContext, y, x []float64, a float64) error {
				for i := range y {
					y[i] += a * x[i]
				}
				return nil
			},
		})
	})
}

func TestRuntimeDispatchIntegration(t *testing.T) {
	r, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(exampleKernels()))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	_, exec := openExecution(t, r, cpuID)
	if exec.Dispatcher() != r.Dispatcher() || !r.Dispatcher().IsFrozen() {
		t.Fatal("expected runtime-owned frozen registry")
	}
	desc, err := descriptor.NewContiguous(descriptor.Float64, descriptor.Shape{3})
	if err != nil {
		t.Fatal(err)
	}
	q := dispatch.Request{Device: exec.Device().Info(), Operands: []descriptor.Descriptor{desc, desc}, Deterministic: true}
	key, err := q.Key()
	if err != nil {
		t.Fatal(err)
	}
	x, y := []float64{1, 2, 3}, []float64{10, 20, 30}
	err = exec.Run(ctx, func(c context.Context, k compute.KernelContext) error {
		f, err := dispatch.Resolve(exec.Dispatcher(), axpyOp, key, q)
		if err != nil {
			return err
		}
		return f(c, k, y, x, 2)
	})
	if err != nil || y[0] != 12 || y[1] != 24 || y[2] != 36 {
		t.Fatalf("AXPY = %v, %v", y, err)
	}
	other := newRuntime(t, cpu.New())
	_, err = dispatch.Resolve(other.Dispatcher(), axpyOp, key, q)
	if !errors.Is(err, dispatch.ErrUnsupportedKernel) {
		t.Fatalf("kernel registry leaked across runtimes: %v", err)
	}
}

func TestRuntimeKernelProviderFailures(t *testing.T) {
	var nilProvider backend.KernelProviderFunc
	_, err := compute.New(ctx, compute.Options{}.WithKernels(nilProvider))
	expectError(t, err, compute.ErrInvalidProvider)
	failure := errors.New("registration failed")
	_, err = compute.New(ctx, compute.Options{}.WithKernels(backend.KernelProviderFunc(func(*dispatch.Registry) error { return failure })))
	expectError(t, err, failure)
	_, err = compute.New(ctx, compute.Options{}.WithKernels(exampleKernels()), compute.Options{}.WithKernels(exampleKernels()))
	expectError(t, err, dispatch.ErrDuplicateCandidate)
	_, err = compute.New(ctx, compute.Options{}.WithKernels(backend.KernelProviderFunc(func(r *dispatch.Registry) error { return r.Freeze() })))
	expectError(t, err, compute.ErrInvalidProvider)
}

func ExampleExecution_Dispatcher() {
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(exampleKernels()))
	if err != nil {
		panic(err)
	}
	defer rt.Close()
	dev, err := rt.Open(ctx, cpuID)
	if err != nil {
		panic(err)
	}
	exec, err := rt.Execution(dev)
	if err != nil {
		panic(err)
	}

	// A real operator wrapper would also validate view lifetime, dimensions and aliasing.
	x, y := []float64{1, 2, 3}, []float64{10, 20, 30}
	desc, err := descriptor.NewContiguous(descriptor.Float64, descriptor.Shape{len(x)})
	if err != nil {
		panic(err)
	}
	request := dispatch.Request{Device: dev.Info(), Operands: []descriptor.Descriptor{desc, desc}}
	key, err := request.Key()
	if err != nil {
		panic(err)
	}
	err = exec.Run(ctx, func(c context.Context, call compute.KernelContext) error {
		kernel, err := dispatch.Resolve(exec.Dispatcher(), axpyOp, key, request)
		if err != nil {
			return err
		}
		return kernel(c, call, y, x, 2)
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(y)
	// Output:
	// [12 24 36]
}
