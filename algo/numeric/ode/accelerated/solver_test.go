package accelerated

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/ode"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/backend/cuda"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func check(t testing.TB, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
func open(t testing.TB, gpu bool) *compute.Execution {
	t.Helper()
	ctx := context.Background()
	var rt *compute.Runtime
	var err error
	if gpu {
		rt, err = compute.New(ctx, compute.Options{}.WithBackend(cuda.New()), compute.Options{}.WithKernels(cuda.Kernels()))
	} else {
		rt, err = compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	}
	check(t, err)
	t.Cleanup(func() { check(t, rt.Close()) })
	ds, err := rt.Devices(ctx)
	if gpu && (errors.Is(err, backend.ErrUnavailable) || err == nil && len(ds) == 0) {
		if os.Getenv("CUDA_REQUIRE_GPU") == "1" {
			t.Fatal("CUDA required", err)
		}
		t.Skipf("CUDA unavailable: %v", err)
	}
	check(t, err)
	var selected device.Info
	for _, d := range ds {
		if !gpu || d.HasFeature(device.Feature("cuda.numerical_ptx8.8")) {
			selected = d
			break
		}
	}
	if selected.ID.Kind == "" {
		if gpu && os.Getenv("CUDA_REQUIRE_NUMERICAL_PTX") != "1" {
			t.Skip("CUDA numerical PTX unavailable")
		}
		t.Fatal("no eligible device")
	}
	d, err := rt.Open(ctx, selected.ID)
	check(t, err)
	e, err := rt.Execution(d)
	check(t, err)
	return e
}
func near(t testing.TB, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length: %v %v", got, want)
	}
	for i, v := range got {
		if math.IsNaN(v) || math.Abs(v-want[i]) > tol*max(1, math.Abs(want[i])) {
			t.Fatalf("[%d] got %.15g want %.15g (tol %g)", i, v, want[i], tol)
		}
	}
}
func TestBackends(t *testing.T) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := open(t, gpu)
			t.Run("Methods", func(t *testing.T) { checkMethods(t, e, gpu) })
			t.Run("Nonlinear", func(t *testing.T) { checkNonlinear(t, e) })
			t.Run("Failures", func(t *testing.T) { checkFailures(t, e) })
			t.Run("Hybrid", func(t *testing.T) { checkHybrid(t, e) })
			t.Run("StiffAndOwnership", func(t *testing.T) { checkStiffAndOwnership(t, e, gpu) })
		})
	}
}
func checkMethods(t *testing.T, e *compute.Execution, gpu bool) {
	ctx := context.Background()
	a := &arena{exec: e}
	t.Cleanup(func() { check(t, a.closeExcept(nil)) })
	raw, err := allocVector[float64](ctx, a, 4)
	check(t, err)
	check(t, write(ctx, raw, []float64{-2, 1, 0, -3}))
	mat, err := matrix(raw, 2, 2)
	check(t, err)
	// A reversed input view must not be modified; the solver owns its result.
	input, err := allocVector[float64](ctx, a, 2)
	check(t, err)
	check(t, write(ctx, input, []float64{2, 1}))
	reversed, err := input.Reverse()
	check(t, err)
	p := Problem{Start: 0, End: .67, Initial: reversed,
		RHS: func(c context.Context, e *compute.Execution, _ float64, y, dy vec) error {
			return linalg.Float64().GEMV(c, e, dy, mat, y, 1, 0)
		},
		Jacobian: func(c context.Context, e *compute.Execution, _ float64, _ vec, j view.Matrix[float64]) error {
			return linalg.Float64().Copy(c, e, j, mat)
		},
	}
	host := ode.Problem{Start: p.Start, End: p.End, Initial: []float64{1, 2},
		RHS: func(_ context.Context, _ float64, y, d []float64) error {
			d[0] = -2*y[0] + y[1]
			d[1] = -3 * y[1]
			return nil
		},
		Jacobian: func(_ context.Context, _ float64, _, j []float64) error { copy(j, []float64{-2, 1, 0, -3}); return nil },
	}
	methods := []ode.Method{ode.Euler, ode.Heun, ode.Midpoint, ode.RK3, ode.RK4, ode.RK23, ode.RK45, ode.BackwardEuler, ode.Trapezoidal, ode.ImplicitMidpoint, ode.BDF2}
	for _, m := range methods {
		t.Run(string(m), func(t *testing.T) {
			o := ode.Options{Method: m, Step: .2, AbsTol: 1e-10, RelTol: 1e-9}
			native, err := ode.Solve(ctx, host, o)
			check(t, err)
			observed := 0
			p2 := p
			p2.Observe = func(_ context.Context, _ *compute.Execution, _ float64, y vec) error {
				observed++
				if (y.Buffer() != nil) != gpu {
					t.Fatal("observer state on wrong storage")
				}
				return nil
			}
			result, err := Solve(ctx, e, p2, o)
			check(t, err)
			defer func() { check(t, result.Close()) }()
			got, err := result.Download(ctx)
			check(t, err)
			near(t, got, native.Y, 2e-8)
			if result.T != p.End || result.Stats.Accepted != native.Stats.Accepted || !slices.Equal(result.Times, native.Times) || len(result.States) != len(native.States) || observed != len(result.Times) {
				t.Fatalf("history: %v %v stats=%+v", result.Times, native.Times, result.Stats)
			}
			for i, state := range result.States {
				near(t, state, native.States[i], 2e-8)
			}
			if (result.Y.Buffer() != nil) != gpu {
				t.Fatal("result not resident")
			}
			if m != ode.BDF2 {
				// All one-step methods exercise the shared adaptive driver. A deliberately
				// large initial step triggers rejections without excessively long tests.
				o = ode.Options{Method: m, Step: .67, Adaptive: true, AbsTolerances: []float64{1e-5, 1e-5}, RelTol: 2e-3, FinalOnly: true}
				n, err := ode.Solve(ctx, host, o)
				check(t, err)
				r, err := Solve(ctx, e, p, o)
				check(t, err)
				defer func() { check(t, r.Close()) }()
				g, err := r.Download(ctx)
				check(t, err)
				near(t, g, n.Y, 3e-7)
				if r.T != p.End || len(r.States) != 0 || len(r.Times) != 0 || r.Stats.Attempts != r.Stats.Accepted+r.Stats.Rejected {
					t.Fatalf("adaptive result: %+v", r.Stats)
				}
				if m == ode.Euler && r.Stats.Rejected == 0 {
					t.Fatal("expected rejection")
				}
			}
		})
	}
	// A backwards nonautonomous step reaches the exact requested endpoint.
	p.Start, p.End = 1, 0
	host.Start, host.End = 1, 0
	p.RHS = func(c context.Context, e *compute.Execution, t float64, _, dy vec) error {
		return vector.Float64().Fill(c, e, dy, 2*t)
	}
	host.RHS = func(_ context.Context, t float64, _, d []float64) error { d[0] = 2 * t; d[1] = 2 * t; return nil }
	o := ode.Options{Method: ode.RK45, Adaptive: true, Step: .37}
	r, err := Solve(ctx, e, p, o)
	check(t, err)
	defer func() { check(t, r.Close()) }()
	n, err := ode.Solve(ctx, host, o)
	check(t, err)
	got, err := r.Download(ctx)
	check(t, err)
	near(t, got, n.Y, 1e-10)
	if r.T != 0 {
		t.Fatal("wrong reverse endpoint")
	}
	original := make([]float64, 2)
	check(t, read(ctx, input, original))
	near(t, original, []float64{2, 1}, 0)
}
func checkNonlinear(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	a := &arena{exec: e}
	defer func() { check(t, a.closeExcept(nil)) }()
	initial, err := allocVector[float64](ctx, a, 2)
	check(t, err)
	check(t, write(ctx, initial, []float64{1, 2}))
	rhs := func(c context.Context, e *compute.Execution, _ float64, y, d vec) error {
		// y'=-y^2 (independent components), using resident nonlinear arithmetic.
		if err := vector.Float64().Copy(c, e, d, y); err != nil {
			return err
		}
		if err := vector.Float64().Mul(c, e, d, y); err != nil {
			return err
		}
		return vector.Float64().Scale(c, e, d, -1)
	}
	p := Problem{Start: 0, End: .4, Initial: initial, RHS: rhs}
	o := ode.Options{Method: ode.Trapezoidal, Step: .2, Adaptive: true, AbsTol: 1e-7, RelTol: 1e-4, FinalOnly: true}
	n, err := ode.Solve(ctx, ode.Problem{Start: 0, End: .4, Initial: []float64{1, 2}, RHS: func(_ context.Context, _ float64, y, d []float64) error {
		for i, v := range y {
			d[i] = -v * v
		}
		return nil
	}}, o)
	check(t, err)
	r, err := Solve(ctx, e, p, o)
	check(t, err)
	defer func() { check(t, r.Close()) }()
	got, err := r.Download(ctx)
	check(t, err)
	near(t, got, n.Y, 2e-7)
	near(t, got, []float64{1 / 1.4, 2 / 1.8}, 1e-3)
	if r.Stats.LinearSolves == 0 || r.Stats.JacobianEvaluations == 0 {
		t.Fatal("resident finite differences unused")
	}
}
func checkFailures(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	a := &arena{exec: e}
	defer func() { check(t, a.closeExcept(nil)) }()
	y, err := allocVector[float64](ctx, a, 1)
	check(t, err)
	check(t, write(ctx, y, []float64{2}))
	p := Problem{Start: 0, End: 1, Initial: y, RHS: func(c context.Context, e *compute.Execution, _ float64, y, d vec) error {
		return vector.Float64().Copy(c, e, d, y)
	},
		Jacobian: func(c context.Context, e *compute.Execution, _ float64, _ vec, j view.Matrix[float64]) error {
			return linalg.Float64().Fill(c, e, j, 1)
		}}
	r, err := Solve(ctx, e, p, ode.Options{Method: ode.BackwardEuler, Step: 1})
	if !errors.Is(err, direct.ErrSingular) || r == nil || r.T != 0 || r.Stats.Accepted != 0 {
		t.Fatalf("singular: %v %v", r, err)
	}
	got, err := r.Download(ctx)
	check(t, err)
	near(t, got, []float64{2}, 0)
	check(t, r.Close())
	check(t, r.Close())
	r, err = Solve(ctx, e, p, ode.Options{Method: ode.BackwardEuler, Step: 1, Adaptive: true, AbsTol: 1e-6, RelTol: 1e-3, FinalOnly: true})
	check(t, err)
	if r.Stats.Rejected == 0 || r.T != 1 {
		t.Fatal("singular not retried")
	}
	check(t, r.Close())
	stop := errors.New("stop")
	p.RHS = func(_ context.Context, _ *compute.Execution, _ float64, _, _ vec) error { return stop }
	r, err = Solve(ctx, e, p, ode.Options{Method: ode.RK45, Step: 1, Adaptive: true})
	if !errors.Is(err, stop) || r.T != 0 || r.Stats.Rejected != 0 {
		t.Fatalf("callback retry: %v %v", r, err)
	}
	check(t, r.Close())
	p.RHS = func(_ context.Context, _ *compute.Execution, _ float64, _, _ vec) error { return nil } // leaves poisoned RHS
	r, err = Solve(ctx, e, p, ode.Options{Method: ode.Euler, Step: 1, Adaptive: true, MinStep: .1})
	if !errors.Is(err, ode.ErrNonFinite) || !errors.Is(err, ode.ErrStepUnderflow) || r.T != 0 {
		t.Fatalf("nonfinite: %v %v", r, err)
	}
	check(t, r.Close())
	p.RHS = func(c context.Context, e *compute.Execution, _ float64, y, d vec) error {
		return vector.Float64().Copy(c, e, d, y)
	}
	calls := 0
	r, err = Solve(ctx, e, p, ode.Options{Step: .25, FinalOnly: true, Observe: func(t float64, y []float64) error {
		calls++
		if calls == 3 {
			return stop
		}
		return nil
	}})
	if !errors.Is(err, stop) || r.T != .5 || len(r.States) != 0 || calls != 3 {
		t.Fatalf("observer: %v %v", r, err)
	}
	b := r.Y.Buffer()
	check(t, r.Close())
	if b != nil && b.Validate() == nil {
		t.Fatal("result buffer not closed")
	}
	if _, err = r.Download(ctx); err == nil {
		t.Fatal("closed result still readable")
	}
	// Endpoints and validation.
	p.End = 0
	r, err = Solve(ctx, e, p, ode.Options{})
	check(t, err)
	if len(r.States) != 1 || r.Stats.FunctionEvaluations != 0 {
		t.Fatalf("zero interval: %+v", r.Stats)
	}
	check(t, r.Close())
	r, err = Solve(ctx, e, p, ode.Options{Method: ode.BDF2, Adaptive: true})
	if r != nil || !errors.Is(err, ode.ErrInvalidOptions) {
		t.Fatalf("bad BDF2 %v %v", r, err)
	}
}
func checkHybrid(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	solver, err := NewLinearSolver(ctx, e, 2)
	check(t, err)
	defer func() { check(t, solver.Close()) }()
	for i := 0; i < 2; i++ {
		a, b := []float64{0, 2, 1, 3}, []float64{4, 7}
		check(t, solver.Solve(ctx, 2, a, b))
		near(t, b, []float64{1, 2}, 1e-12)
	}
	if err := solver.Solve(ctx, 2, []float64{1, 2, 2, 4}, []float64{1, 2}); !errors.Is(err, direct.ErrSingular) {
		t.Fatal(err)
	}
	o := ode.Options{Method: ode.BackwardEuler, Step: .1}
	p := ode.Problem{Start: 0, End: 1, Initial: []float64{1, 2}, RHS: func(_ context.Context, _ float64, y, d []float64) error {
		d[0] = -10 * y[0]
		d[1] = -2 * y[1]
		return nil
	}}
	native, err := ode.Solve(ctx, p, o)
	check(t, err)
	o.Newton.LinearSolve = solver.Solve
	hybrid, err := ode.Solve(ctx, p, o)
	check(t, err)
	near(t, hybrid.Y, native.Y, 1e-9)
}

func checkStiffAndOwnership(t *testing.T, e *compute.Execution, gpu bool) {
	ctx := context.Background()
	a := &arena{exec: e}
	defer func() { check(t, a.closeExcept(nil)) }()
	input, err := allocVector[float64](ctx, a, 1)
	check(t, err)
	check(t, write(ctx, input, []float64{1}))
	p := Problem{Start: 0, End: 1, Initial: input, RHS: func(c context.Context, e *compute.Execution, _ float64, y, d vec) error {
		if err := vector.Float64().Copy(c, e, d, y); err != nil {
			return err
		}
		return vector.Float64().Scale(c, e, d, -1000)
	},
		Jacobian: func(c context.Context, e *compute.Execution, _ float64, _ vec, j view.Matrix[float64]) error {
			return linalg.Float64().Fill(c, e, j, -1000)
		}}
	var baseline int64
	if gpu {
		m, err := e.MemoryStats(ctx)
		check(t, err)
		baseline = m.DeviceInUse
	}
	r, err := Solve(ctx, e, p, ode.Options{Method: ode.BackwardEuler, Step: .125, AbsTol: 1e-30, RelTol: 1e-10, FinalOnly: true})
	check(t, err)
	got, err := r.Download(ctx)
	check(t, err)
	if math.Abs(got[0]-math.Pow(126, -8)) > 1e-25 {
		t.Fatalf("stiff solve = %g", got[0])
	}
	if gpu {
		m, err := e.MemoryStats(ctx)
		check(t, err)
		if m.DeviceInUse != baseline+8 {
			t.Fatalf("workspace live bytes %d, baseline %d", m.DeviceInUse, baseline)
		}
	}
	check(t, r.Close())
	canceled, cancel := context.WithCancel(ctx)
	p.Observe = func(_ context.Context, _ *compute.Execution, t float64, _ vec) error {
		if t > 0 {
			cancel()
		}
		return nil
	}
	r, err = Solve(canceled, e, p, ode.Options{Method: ode.BackwardEuler, Step: .125, FinalOnly: true})
	if !errors.Is(err, context.Canceled) || r == nil || r.T != .125 {
		t.Fatalf("cancel: %+v %v", r, err)
	}
	check(t, r.Close())
	if gpu {
		m, err := e.MemoryStats(ctx)
		check(t, err)
		if m.DeviceInUse != baseline {
			t.Fatalf("leaked device buffers: %d != %d", m.DeviceInUse, baseline)
		}
	}
}

// Benchmark identical fixed-step RK45 problems, including solver workspace
// construction and cleanup. CUDA input upload is outside the timed interval;
// the final device result is not downloaded.
func BenchmarkRK45Backends(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{4, 4096, 65536} {
		b.Run(fmt.Sprintf("N%d", n), func(b *testing.B) {
			initial := make([]float64, n)
			for i := range initial {
				initial[i] = 1
			}
			o := ode.Options{Method: ode.RK45, Step: .125, FinalOnly: true}
			b.Run("Native", func(b *testing.B) {
				p := ode.Problem{Start: 0, End: 1, Initial: initial, RHS: func(_ context.Context, _ float64, y, d []float64) error { copy(d, y); return nil }}
				warm, err := ode.Solve(ctx, p, o)
				check(b, err)
				for _, v := range warm.Y {
					if math.Abs(v-math.E) > 5e-7 {
						b.Fatalf("incorrect native result: %g", v)
					}
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					_, err := ode.Solve(ctx, p, o)
					check(b, err)
				}
			})
			for _, gpu := range []bool{false, true} {
				name := "ComputeCPU"
				if gpu {
					name = "CUDA"
				}
				b.Run(name, func(b *testing.B) {
					e := open(b, gpu)
					a := &arena{exec: e}
					b.Cleanup(func() { check(b, a.closeExcept(nil)) })
					v, err := allocVector[float64](ctx, a, n)
					check(b, err)
					check(b, write(ctx, v, initial))
					p := Problem{Start: 0, End: 1, Initial: v, RHS: func(c context.Context, e *compute.Execution, _ float64, y, d vec) error {
						return vector.Float64().Copy(c, e, d, y)
					}}
					// Warm module loading and allocation caches before the timer.
					r, err := Solve(ctx, e, p, o)
					check(b, err)
					warm, err := r.Download(ctx)
					check(b, err)
					for _, v := range warm {
						if math.Abs(v-math.E) > 5e-7 {
							b.Fatalf("incorrect compute result: %g", v)
						}
					}
					check(b, r.Close())
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						r, err := Solve(ctx, e, p, o)
						check(b, err)
						check(b, r.Close())
					}
				})
			}
		})
	}
}
