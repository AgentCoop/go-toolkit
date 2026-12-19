package reduction_test

import (
	"context"
	"errors"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func TestSupportsWeightedErrorNorm(t *testing.T) {
	ctx := context.Background()
	ops := reduction.Float64()
	calls := 0
	provider := backend.KernelProviderFunc(func(r *dispatch.Registry) error {
		return dispatch.Register(r, ops.WeightedErrorOp,
			dispatch.Key{Device: device.KindCPU, DType: descriptor.Float64, Layout: descriptor.Strided},
			dispatch.Candidate[reduction.WeightedErrorKernel[float64]]{
				ID: "test.contiguous", Driver: "go",
				// Deliberately not deterministic, and only supports contiguous views.
				SupportsVector: func(vs []dispatch.VectorOperand) bool {
					if len(vs) != 4 {
						return false
					}
					for _, v := range vs {
						if v.Stride != 1 {
							return false
						}
					}
					return true
				},
				Kernel: func(context.Context, compute.KernelContext, view.Vector[float64], view.Vector[float64], view.Vector[float64], view.Vector[float64], float64) (float64, error) {
					calls++
					return 42, nil
				},
			})
	})
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(provider))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := rt.Close(); err != nil {
			t.Error(err)
		}
	})
	id := device.ID{Kind: device.KindCPU, Driver: "go"}
	dev, err := rt.Open(ctx, id)
	if err != nil {
		t.Fatal(err)
	}
	e, err := rt.Execution(dev)
	if err != nil {
		t.Fatal(err)
	}
	deterministic, err := rt.ExecutionWithOptions(dev, compute.ExecutionOptions{Deterministic: true})
	if err != nil {
		t.Fatal(err)
	}
	x, err := view.NewVector(dev, []float64{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	rev, err := x.Reverse()
	if err != nil {
		t.Fatal(err)
	}
	short, err := x.Slice(0, 2)
	if err != nil {
		t.Fatal(err)
	}
	other, err := rt.Open(ctx, id)
	if err != nil {
		t.Fatal(err)
	}
	foreign, err := view.NewVector(other, []float64{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	cases := []struct {
		name string
		c    context.Context
		e    *compute.Execution
		b    view.Vector[float64]
		rtol float64
		want bool
		err  error
	}{
		{"supported", ctx, e, x, 0.01, true, nil},
		{"strided unsupported", ctx, e, rev, 0.01, false, nil},
		{"deterministic unsupported", ctx, deterministic, x, 0.01, false, nil},
		{"length mismatch", ctx, e, short, 0.01, false, vector.ErrLengthMismatch},
		{"invalid tolerance", ctx, e, x, -1, false, reduction.ErrTolerance},
		{"foreign view", ctx, e, foreign, 0.01, false, view.ErrDeviceMismatch},
		{"cancellation", canceled, e, x, 0.01, false, context.Canceled},
		{"nil context", nil, e, x, 0.01, false, compute.ErrInvalidContext},
		{"nil execution", ctx, nil, x, 0.01, false, compute.ErrInvalidExecution},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ok, err := ops.SupportsWeightedErrorNorm(tc.c, tc.e, x, tc.b, x, x, tc.rtol)
			if ok != tc.want || !errors.Is(err, tc.err) {
				t.Fatalf("got (%v,%v), want (%v,%v)", ok, err, tc.want, tc.err)
			}
		})
	}
	if calls != 0 {
		t.Fatal("capability probe executed a kernel")
	}
	q, err := ops.WeightedErrorNorm(ctx, e, x, x, x, x, 0.01)
	if err != nil || q != 42 || calls != 1 {
		t.Fatalf("execution: %v %v, calls=%d", q, err, calls)
	}
	// Existing provider-side and new consumer-side sentinels must remain
	// equivalent for every operation returning a missing-kernel error.
	_, err = ops.WeightedErrorNorm(ctx, deterministic, x, x, x, x, 0.01)
	if !errors.Is(err, compute.ErrUnsupportedKernel) || !errors.Is(err, dispatch.ErrUnsupportedKernel) {
		t.Fatalf("missing kernel: %v", err)
	}
	if err := dev.Close(); err != nil {
		t.Fatal(err)
	}
	ok, err := ops.SupportsWeightedErrorNorm(ctx, e, x, x, x, x, 0.01)
	if ok || !errors.Is(err, compute.ErrClosed) {
		t.Fatalf("closed device: %v, %v", ok, err)
	}
}
