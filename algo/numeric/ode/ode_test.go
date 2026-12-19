package ode

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/nonlinear"
)

func expRHS(_ context.Context, _ float64, y, d []float64) error {
	for i, v := range y {
		d[i] = v
	}
	return nil
}
func require(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
func closeTo(t *testing.T, got, want, tol float64) {
	t.Helper()
	if math.IsNaN(got) || math.Abs(got-want) > tol {
		t.Fatalf("got %.17g want %.17g (tol %g)", got, want, tol)
	}
}

func TestFixedConvergenceOrders(t *testing.T) {
	for _, tc := range []struct {
		m     Method
		order int
	}{
		{Euler, 1}, {Heun, 2}, {Midpoint, 2}, {RK3, 3}, {RK4, 4}, {RK23, 3}, {RK45, 5},
		{BackwardEuler, 1}, {Trapezoidal, 2}, {ImplicitMidpoint, 2}, {BDF2, 2},
	} {
		t.Run(string(tc.m), func(t *testing.T) {
			solve := func(h float64) float64 {
				initial := []float64{1}
				r, err := Solve(context.Background(), Problem{Start: 0, End: 1, Initial: initial, RHS: expRHS}, Options{Method: tc.m, Step: h, AbsTol: 1e-12, RelTol: 1e-10, FinalOnly: true})
				require(t, err)
				if r.T != 1 || initial[0] != 1 || r.Stats.Rejected != 0 || len(r.States) != 0 || len(r.Times) != 0 {
					t.Fatalf("bad fixed result: %+v", r)
				}
				return math.Abs(r.Y[0] - math.E)
			}
			coarse, fine := solve(.125), solve(.0625)
			observed := math.Log2(coarse / fine)
			if observed < float64(tc.order)-.4 {
				t.Fatalf("order %.4f, expected %d; errors %g %g", observed, tc.order, coarse, fine)
			}
		})
	}
}
func TestAdaptiveMethods(t *testing.T) {
	for _, m := range []Method{Euler, Heun, Midpoint, RK3, RK4, RK23, RK45, BackwardEuler, Trapezoidal, ImplicitMidpoint} {
		t.Run(string(m), func(t *testing.T) {
			r, err := Solve(context.Background(), Problem{Start: 0, End: 1, Initial: []float64{1}, RHS: expRHS}, Options{
				Method: m, Adaptive: true, Step: 1, MaxStep: 1, AbsTol: 1e-9, RelTol: 1e-6,
			})
			require(t, err)
			if r.T != 1 || r.Stats.Rejected == 0 || r.Stats.Attempts != r.Stats.Accepted+r.Stats.Rejected || len(r.States) != r.Stats.Accepted+1 || len(r.Times) != len(r.States) {
				t.Fatalf("invalid adaptive result: %+v", r.Stats)
			}
			tol := 1e-2
			if m != Euler && m != BackwardEuler {
				tol = 2e-4
			}
			if m == RK45 || m == RK4 {
				tol = 1e-5
			}
			closeTo(t, r.Y[0], math.E, tol)
			for i := 1; i < len(r.Times); i++ {
				if r.Times[i] <= r.Times[i-1] {
					t.Fatal("nonmonotone history")
				}
			}
			r.Y[0] = 0
			if r.States[len(r.States)-1][0] == 0 || r.States[0][0] != 1 {
				t.Fatal("history aliases final or initial state")
			}
		})
	}
}
func TestAdaptiveToleranceAndReverse(t *testing.T) {
	ctx := context.Background()
	osc := func(_ context.Context, _ float64, y, d []float64) error { d[0] = y[1]; d[1] = -y[0]; return nil }
	p := Problem{Start: 0, End: 10, Initial: []float64{1, 0}, RHS: osc}
	loose, err := Solve(ctx, p, Options{Method: RK45, Adaptive: true, Step: 2, AbsTol: 1e-5, RelTol: 1e-4})
	require(t, err)
	tight, err := Solve(ctx, p, Options{Method: RK45, Adaptive: true, Step: 2, MaxStep: .4, AbsTolerances: []float64{1e-11, 1e-11}, RelTol: 1e-10})
	require(t, err)
	errNorm := func(r *Result) float64 { return math.Hypot(r.Y[0]-math.Cos(10), r.Y[1]+math.Sin(10)) }
	if errNorm(tight) >= errNorm(loose)/10 || tight.Stats.Accepted <= loose.Stats.Accepted {
		t.Fatalf("tolerance control not effective: %g %g", errNorm(loose), errNorm(tight))
	}
	for i := 1; i < len(tight.Times); i++ {
		if tight.Times[i]-tight.Times[i-1] > .4+1e-14 {
			t.Fatal("max step exceeded")
		}
	}
	rev, err := Solve(ctx, Problem{Start: 10, End: 0, Initial: tight.Y, RHS: osc}, Options{Method: RK45, Adaptive: true, Step: .7, AbsTol: 1e-11, RelTol: 1e-10})
	require(t, err)
	closeTo(t, rev.Y[0], 1, 2e-9)
	closeTo(t, rev.Y[1], 0, 2e-9)
	if rev.T != 0 {
		t.Fatal("incorrect reverse endpoint")
	}
	for i := 1; i < len(rev.Times); i++ {
		if rev.Times[i] >= rev.Times[i-1] {
			t.Fatal("reverse time not decreasing")
		}
	}
}
func TestStiffLinear(t *testing.T) {
	ctx := context.Background()
	p := Problem{Start: 0, End: 1, Initial: []float64{1}, RHS: func(_ context.Context, _ float64, y, d []float64) error { d[0] = -1000 * y[0]; return nil },
		Jacobian: func(_ context.Context, _ float64, _, j []float64) error { j[0] = -1000; return nil }}
	be, err := Solve(ctx, p, Options{Method: BackwardEuler, Step: .125, AbsTol: 1e-30, RelTol: 1e-10})
	require(t, err)
	closeTo(t, be.Y[0], math.Pow(126, -8), 1e-25)
	if be.Stats.LinearSolves == 0 || be.Stats.JacobianEvaluations == 0 {
		t.Fatal("implicit solve missing")
	}
	for _, m := range []Method{Trapezoidal, ImplicitMidpoint, BDF2} {
		r, err := Solve(ctx, p, Options{Method: m, Step: .125, AbsTol: 1e-20, RelTol: 1e-10})
		require(t, err)
		for _, state := range r.States {
			if math.Abs(state[0]) > 1.000001 {
				t.Fatalf("%s unstable: %v", m, state)
			}
		}
	}
	r, err := Solve(ctx, p, Options{Method: Euler, Step: .125})
	require(t, err)
	if math.Abs(r.Y[0]) < 1e6 {
		t.Fatal("expected explicit Euler instability")
	}
}
func TestImplicitNonlinearAndCustomLinearSolver(t *testing.T) {
	p := Problem{Start: 0, End: 1, Initial: []float64{1}, RHS: func(_ context.Context, _ float64, y, d []float64) error { d[0] = -y[0] * y[0]; return nil }}
	calls := 0
	ls := func(ctx context.Context, n int, a, b []float64) error {
		calls++
		return direct.SolveInPlace(ctx, n, a, b)
	}
	o := Options{Method: Trapezoidal, Step: .1, Adaptive: true, RelTol: 1e-8, AbsTol: 1e-10, Newton: nonlinear.NewtonOptions{LinearSolve: ls}}
	fd, err := Solve(context.Background(), p, o)
	require(t, err)
	if calls == 0 || fd.Stats.LinearSolves != calls || fd.Stats.JacobianEvaluations == 0 {
		t.Fatal("linear solve hook unused")
	}
	p.Jacobian = func(_ context.Context, _ float64, y, j []float64) error { j[0] = -2 * y[0]; return nil }
	analytic, err := Solve(context.Background(), p, o)
	require(t, err)
	closeTo(t, fd.Y[0], .5, 2e-6)
	closeTo(t, analytic.Y[0], fd.Y[0], 1e-8)
	if analytic.Stats.FunctionEvaluations >= fd.Stats.FunctionEvaluations {
		t.Fatal("analytical Jacobian should require fewer RHS evaluations")
	}
}
func TestBDF2ShortenedStepAndTimeDependence(t *testing.T) {
	rhs := func(_ context.Context, t float64, _, d []float64) error { d[0] = 2 * t; return nil }
	r, err := Solve(context.Background(), Problem{Start: 1, End: 2, Initial: []float64{1}, RHS: rhs}, Options{Method: BDF2, Step: .3, AbsTol: 1e-12, RelTol: 1e-10})
	require(t, err)
	if r.T != 2 || r.Stats.Accepted != 4 {
		t.Fatalf("partial endpoint: %v", r.Times)
	}
	// BDF2 is exact for quadratic data after its BE startup. Refining reduces
	// the startup error quadratically.
	fine, err := Solve(context.Background(), Problem{Start: 1, End: 2, Initial: []float64{1}, RHS: rhs}, Options{Method: BDF2, Step: .15, AbsTol: 1e-12, RelTol: 1e-10})
	require(t, err)
	if math.Abs(fine.Y[0]-4) > math.Abs(r.Y[0]-4)/2.5 {
		t.Fatalf("bad BDF2 refinement %v %v", r.Y, fine.Y)
	}
	for _, m := range []Method{RK4, RK45, Trapezoidal, ImplicitMidpoint} {
		sol, err := Solve(context.Background(), Problem{Start: 2, End: 1, Initial: []float64{4}, RHS: rhs}, Options{Method: m, Step: .3})
		require(t, err)
		closeTo(t, sol.Y[0], 1, 1e-8)
	}
}
func TestPartialResultAndValidation(t *testing.T) {
	ctx := context.Background()
	p := Problem{Start: 0, End: 1, Initial: []float64{1}, RHS: expRHS}
	for _, o := range []Options{{Method: "unknown"}, {Method: BDF2, Adaptive: true}, {Step: -1}, {AbsTol: math.NaN()}, {AbsTolerances: []float64{1, 2}}, {MinStep: 2, MaxStep: 1}, {MaxSteps: -1}, {Newton: nonlinear.NewtonOptions{MaxIterations: -1}}} {
		r, err := Solve(ctx, p, o)
		if r != nil || !errors.Is(err, ErrInvalidOptions) {
			t.Fatalf("opts %+v: %v %v", o, r, err)
		}
	}
	bad := p
	bad.Initial = []float64{math.Inf(1)}
	if r, err := Solve(ctx, bad, Options{}); r != nil || !errors.Is(err, ErrInvalidProblem) {
		t.Fatalf("bad input: %v %v", r, err)
	}
	r, err := Solve(ctx, p, Options{Method: Euler, Step: .1, MaxSteps: 2})
	if !errors.Is(err, ErrMaxSteps) || r.Stats.Accepted != 2 || r.T != .2 || len(r.States) != 3 {
		t.Fatalf("max steps: %+v %v", r, err)
	}
	stop := errors.New("stop")
	var observations []float64
	r, err = Solve(ctx, p, Options{Method: RK4, Step: .25, FinalOnly: true, Observe: func(t float64, y []float64) error {
		observations = append(observations, t)
		if len(observations) == 3 {
			return stop
		}
		return nil
	}})
	if !errors.Is(err, stop) || r.T != .5 || !slices.Equal(observations, []float64{0, .25, .5}) || len(r.States) != 0 {
		t.Fatalf("observer: %v %v %v", observations, r, err)
	}
	// A callback error is fatal, not an ordinary rejected adaptive step.
	p.RHS = func(_ context.Context, t float64, y, d []float64) error {
		if t > .25 {
			return fmt.Errorf("callback: %w", ErrNonFinite)
		}
		return expRHS(ctx, t, y, d)
	}
	r, err = Solve(ctx, p, Options{Method: RK45, Adaptive: true, Step: 1})
	if !errors.Is(err, ErrNonFinite) || r.Stats.Rejected != 0 || r.T != 0 {
		t.Fatalf("callback error swallowed: %+v %v", r, err)
	}
	p.RHS = func(_ context.Context, _ float64, _, d []float64) error { d[0] = math.NaN(); return nil }
	r, err = Solve(ctx, p, Options{Method: RK4, Adaptive: true, Step: 1, MinStep: .1})
	if !errors.Is(err, ErrStepUnderflow) || !errors.Is(err, ErrNonFinite) || r.T != 0 || r.Stats.Rejected == 0 {
		t.Fatalf("adaptive nonfinite: %+v %v", r, err)
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	p.RHS = expRHS
	r, err = Solve(canceled, p, Options{})
	if !errors.Is(err, context.Canceled) || r == nil || r.Stats.Attempts != 0 {
		t.Fatalf("cancellation: %+v %v", r, err)
	}
	p.Start = p.End
	r, err = Solve(ctx, p, Options{})
	require(t, err)
	if len(r.States) != 1 || r.Stats.FunctionEvaluations != 0 || r.Y[0] != 1 {
		t.Fatalf("zero interval: %+v", r)
	}
}
func TestImplicitFailureDoesNotCommit(t *testing.T) {
	// Backward Euler with h=1 and y'=y has a singular residual Jacobian.
	p := Problem{Start: 0, End: 1, Initial: []float64{2}, RHS: expRHS, Jacobian: func(_ context.Context, _ float64, _, j []float64) error { j[0] = 1; return nil }}
	r, err := Solve(context.Background(), p, Options{Method: BackwardEuler, Step: 1})
	if !errors.Is(err, direct.ErrSingular) || r.Y[0] != 2 || r.T != 0 || r.Stats.Accepted != 0 {
		t.Fatalf("singular step: %+v %v", r, err)
	}
	r, err = Solve(context.Background(), p, Options{Method: BackwardEuler, Step: 1, Adaptive: true, AbsTol: 1e-6, RelTol: 1e-4})
	require(t, err)
	if r.Stats.Rejected == 0 || r.T != 1 {
		t.Fatalf("adaptive implicit did not retry: %+v", r)
	}
}
func TestRepresentability(t *testing.T) {
	start := 1e16
	end := math.Nextafter(start, math.Inf(1))
	p := Problem{Start: start, End: end, Initial: []float64{1}, RHS: expRHS}
	r, err := Solve(context.Background(), p, Options{Method: Euler, Step: .01})
	if !errors.Is(err, ErrStepUnderflow) || r.T != start {
		t.Fatalf("time stagnation: %+v %v", r, err)
	}
}
func BenchmarkRK45(b *testing.B) {
	p := Problem{Start: 0, End: 10, Initial: []float64{1, 2, 3, 4}, RHS: expRHS}
	o := Options{Method: RK45, Adaptive: true, FinalOnly: true}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if _, err := Solve(context.Background(), p, o); err != nil {
			b.Fatal(err)
		}
	}
}

func TestCoupledImplicit(t *testing.T) {
	p := Problem{Start: 0, End: .8, Initial: []float64{1, 2}, RHS: func(_ context.Context, _ float64, y, d []float64) error {
		d[0] = -2*y[0] + y[1]
		d[1] = -3 * y[1]
		return nil
	}}
	options := Options{Method: ImplicitMidpoint, Step: .5, Adaptive: true, AbsTol: 1e-10, RelTol: 1e-9}
	fd, err := Solve(context.Background(), p, options)
	require(t, err)
	p.Jacobian = func(_ context.Context, _ float64, _, j []float64) error { copy(j, []float64{-2, 1, 0, -3}); return nil }
	a, err := Solve(context.Background(), p, options)
	require(t, err)
	for i, v := range []float64{math.Exp(-1.6) * (1 + 2*(1-math.Exp(-.8))), 2 * math.Exp(-2.4)} {
		closeTo(t, a.Y[i], v, 2e-6)
		closeTo(t, fd.Y[i], a.Y[i], 2e-8)
	}
}
func TestSmallIncrementDoesNotFreeze(t *testing.T) {
	ctx := context.Background()
	constant := func(_ context.Context, _ float64, _, d []float64) error { d[0] = 1e-10; return nil }
	// The residual at the initial guess is below ordinary Newton tolerance,
	// but repeated accepted steps must still integrate the nonzero derivative.
	r, err := Solve(ctx, Problem{Start: 0, End: 1, Initial: []float64{1}, RHS: constant}, Options{Method: BackwardEuler, Step: .125})
	require(t, err)
	closeTo(t, r.Y[0], 1+1e-10, 1e-14)
	big := func(_ context.Context, _ float64, _, d []float64) error { d[0] = 3; return nil }
	r, err = Solve(ctx, Problem{Start: 0, End: 1, Initial: []float64{1e16}, RHS: big}, Options{Method: RK4, Step: 1})
	require(t, err)
	if r.Y[0] != 1e16+4 {
		t.Fatalf("weighted increments lost to rounding: %g", r.Y[0])
	}
}
