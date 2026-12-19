package accelerated

import (
	"context"
	"errors"
	"math"
	"testing"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Select real CPU reference kernels into a smaller test registry. The test
// itself plays the role of a provider, so dispatch is intentionally used only
// in this setup, not in the solver's production code.
func registerReference[F any](t *testing.T, r *dispatch.Registry, ref *compute.Execution, op dispatch.Operation[F], arity int) {
	t.Helper()
	operands := make([]dispatch.VectorOperand, arity)
	for i := range operands {
		operands[i] = dispatch.VectorOperand{DType: descriptor.Float64, Length: 2, Stride: 1}
	}
	f, err := compute.ResolveVector(ref, op, operands...)
	check(t, err)
	check(t, dispatch.Register(r, op, dispatch.Key{Device: device.KindCPU, DType: descriptor.Float64, Layout: descriptor.Strided},
		dispatch.Candidate[F]{ID: "test.reference", Driver: "go", Deterministic: true, Kernel: f}))
}

func TestOptionalFusedKernels(t *testing.T) {
	ctx := context.Background()
	ref := open(t, false)
	v := vector.Float64()
	ew := elementwise.Float64()
	for _, mode := range []string{"missing", "two-terms-only", "execution-failure"} {
		t.Run(mode, func(t *testing.T) {
			probes, calls := 0, 0
			failed := errors.Join(errors.New("fused kernel execution failed"), compute.ErrUnsupportedKernel)
			provider := backend.KernelProviderFunc(func(r *dispatch.Registry) error {
				registerReference(t, r, ref, v.FillOp, 1)
				registerReference(t, r, ref, v.CopyOp, 2)
				registerReference(t, r, ref, v.ScaleOp, 1)
				registerReference(t, r, ref, v.AXPYOp, 2)
				registerReference(t, r, ref, v.AddOp, 2)
				registerReference(t, r, ref, v.NormInfOp, 1)
				registerReference(t, r, ref, ew.AbsOp, 2)
				registerReference(t, r, ref, ew.ClampOp, 2)
				registerReference(t, r, ref, ew.RealBinaryOp.Sync, 3)
				registerReference(t, r, ref, ew.ArithmeticOp.Sync, 3)
				// No weighted norm or finite predicate kernels are registered;
				// synchronous ODE must use the existing composed operations.
				if mode == "missing" {
					return nil
				}
				fn, err := compute.ResolveVector(ref, v.LinearCombinationOp,
					dispatch.VectorOperand{DType: descriptor.Float64, Length: 2, Stride: 1},
					dispatch.VectorOperand{DType: descriptor.Float64, Length: 2, Stride: 1},
					dispatch.VectorOperand{DType: descriptor.Float64, Length: 2, Stride: 1})
				if err != nil {
					return err
				}
				return dispatch.Register(r, v.LinearCombinationOp, dispatch.Key{Device: device.KindCPU, DType: descriptor.Float64, Layout: descriptor.Strided},
					dispatch.Candidate[vector.CombinationKernel[float64]]{
						ID: "test.two_terms", Driver: "go", Deterministic: true,
						SupportsVector: func(ops []dispatch.VectorOperand) bool {
							probes++
							return len(ops) == 3 // destination + exactly two terms
						},
						Kernel: func(c context.Context, k compute.KernelContext, d vec, x []vec, coeffs []float64) error {
							calls++
							if mode == "execution-failure" {
								return failed
							}
							return fn(c, k, d, x, coeffs)
						},
					})
			})
			rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(provider))
			check(t, err)
			t.Cleanup(func() { check(t, rt.Close()) })
			dev, err := rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"})
			check(t, err)
			e, err := rt.Execution(dev)
			check(t, err)
			initial, err := view.NewVector(dev, []float64{1, 2})
			check(t, err)

			// Exercise exact arity eligibility and caching of misses/bindings.
			// A one-term metadata probe would incorrectly disable this kernel.
			a, err := view.NewVector(dev, []float64{2, 3})
			check(t, err)
			b, err := view.NewVector(dev, []float64{4, 5})
			check(t, err)
			d, err := view.NewVector(dev, []float64{0, 0})
			check(t, err)
			w := workspace{exec: e, ops: v, fills: make(map[vectorKey]*vector.PreparedFill[float64])}
			if mode == "execution-failure" {
				err := w.combine(ctx, d, []vec{a}, []float64{1}, nil, 2, b, true)
				if !errors.Is(err, failed) || calls != 1 {
					t.Fatalf("execution failure not propagated: %v, calls=%d", err, calls)
				}
				near(t, []float64{d.At(0), d.At(1)}, []float64{0, 0}, 0)
				return
			}
			for i := 0; i < 3; i++ {
				check(t, w.combine(ctx, d, []vec{a}, []float64{1}, nil, 2, b, true))
				near(t, []float64{d.At(0), d.At(1)}, []float64{8, 11}, 0)
				check(t, w.combine(ctx, d, []vec{a, b}, []float64{1, 1}, nil, 2, initial, true))
				near(t, []float64{d.At(0), d.At(1)}, []float64{13, 18}, 0)
			}
			if mode == "two-terms-only" && (probes != 2 || calls != 3) {
				t.Fatalf("expected one probe per binding, including miss; probes=%d calls=%d", probes, calls)
			}
			// Run a numerical integration with all optional fused reductions
			// absent and either no combination or a partially eligible one.
			result, err := Solve(ctx, e, Problem{Start: 0, End: 1, Initial: initial,
				RHS: func(c context.Context, e *compute.Execution, _ float64, y, d vec) error {
					if err := v.Copy(c, e, d, y); err != nil {
						return err
					}
					return v.Scale(c, e, d, -2)
				},
			}, ode.Options{Method: ode.RK45, Adaptive: true, Step: 0.25, AbsTol: 1e-10, RelTol: 1e-8, FinalOnly: true})
			if result != nil {
				defer func() { check(t, result.Close()) }()
			}
			check(t, err)
			got, err := result.Download(ctx)
			check(t, err)
			near(t, got, []float64{math.Exp(-2), 2 * math.Exp(-2)}, 1e-7)
		})
	}
}
