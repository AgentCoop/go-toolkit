package view_test

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
)

type axpy func(context.Context, compute.KernelContext, view.Vector[float64], view.Vector[float64], float64) error

var axpyOp = dispatch.Define[axpy]("test.view.axpy")
var unsafeOutput = errors.New("output aliases another logical element or partially overlaps input")

func TestViewDispatchPipeline(t *testing.T) {
	key := dispatch.Key{Device: cpuID.Kind, DType: descriptor.Float64, Layout: descriptor.Strided}
	p := backend.KernelProviderFunc(func(r *dispatch.Registry) error {
		return dispatch.Register(r, axpyOp, key, dispatch.Candidate[axpy]{
			ID: "go", Driver: "go", Deterministic: true,
			Kernel: func(_ context.Context, _ compute.KernelContext, y, x view.Vector[float64], alpha float64) error {
				for i := 0; i < y.Len(); i++ {
					y.Set(i, y.At(i)+alpha*x.At(i))
				}
				return nil
			},
		})
	})
	rt := must(compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(p)))
	defer rt.Close()
	dev := must(rt.Open(ctx, cpuID))
	exec := must(rt.Execution(dev))
	run := func(y, x view.Vector[float64], alpha float64) error {
		if err := y.ValidateFor(exec); err != nil {
			return err
		}
		if err := x.ValidateFor(exec); err != nil {
			return err
		}
		if y.Len() != x.Len() {
			return fmt.Errorf("length mismatch")
		}
		if y.MaySelfOverlap() || y.Alias(x) == view.MayOverlap {
			return unsafeOutput
		}
		req := dispatch.Request{Device: dev.Info(), Operands: []descriptor.Descriptor{y.Descriptor(), x.Descriptor()}}
		f, err := dispatch.Resolve(exec.Dispatcher(), axpyOp, key, req)
		if err != nil {
			return err
		}
		return exec.Run(ctx, func(c context.Context, k compute.KernelContext) error { return f(c, k, y, x, alpha) })
	}
	data := []float64{10, 20, 30}
	y := must(view.NewVector(dev, data))
	x := must(must(view.NewVector(dev, []float64{1, 2, 3})).Reverse())
	check(t, run(y, x, 2), nil)
	if data[0] != 16 || data[1] != 24 || data[2] != 32 {
		t.Fatalf("strided result = %v", data)
	}
	check(t, run(y, y, 1), nil)
	if data[0] != 32 || data[1] != 48 || data[2] != 64 {
		t.Fatalf("exact alias result = %v", data)
	}
	partialData := []float64{1, 2, 3, 4}
	a := must(view.NewVector(dev, partialData[:3]))
	b := must(view.NewVector(dev, partialData[1:]))
	check(t, run(a, b, 1), unsafeOutput)
	broadcast := must(view.NewStridedVector(dev, []float64{1}, 0, 3, 0))
	check(t, run(broadcast, x, 1), unsafeOutput)
}
