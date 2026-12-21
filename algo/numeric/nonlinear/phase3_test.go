package nonlinear

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestPhase3NewtonFD(t *testing.T) {
	f := func(_ context.Context, x, r []float64) error { r[0] = x[0]*x[0] - 2; return nil }
	x := []float64{1.}
	var w NewtonWorkspace
	s, e := w.Solve(context.Background(), x, f, nil, nil, NewtonOptions{StepLimit: func(_, _ []float64) float64 { return .75 }, MaxIterations: 40})
	if e != nil || s.LimitedSteps == 0 || math.Abs(x[0]-math.Sqrt2) > 1e-9 {
		t.Fatal(x, s, e)
	}
}
func TestBroyden(t *testing.T) {
	f := func(_ context.Context, x, r []float64) error {
		r[0] = x[0]*x[0] + x[1] - 3
		r[1] = x[0] + x[1]*x[1] - 3
		return nil
	}
	x := []float64{1, 1}
	var w BroydenWorkspace
	s, e := w.Solve(context.Background(), x, f, nil, nil, BroydenOptions{})
	want := (math.Sqrt(13) - 1) / 2
	if e != nil || s.RankOneUpdates == 0 || s.JacobianEvaluations >= s.LinearSolves || math.Abs(x[0]-want) > 1e-9 || math.Abs(x[1]-want) > 1e-9 {
		t.Fatal(x, s, e)
	}
}
func TestNewtonKrylov(t *testing.T) {
	f := func(_ context.Context, x, r []float64) error {
		for i, v := range x {
			r[i] = v*v - 2
		}
		return nil
	}
	jvp := func(_ context.Context, x, v, r []float64) error {
		for i, z := range x {
			r[i] = 2 * z * v[i]
		}
		return nil
	}
	for _, j := range []JacobianProduct{nil, jvp} {
		x := make([]float64, 100)
		for i := range x {
			x[i] = 1 + float64(i)/100
		}
		var w KrylovWorkspace
		s, e := w.Solve(context.Background(), x, f, j, nil, KrylovOptions{})
		if e != nil || s.JacobianProducts == 0 {
			t.Fatal(s, e)
		}
		for _, v := range x {
			if math.Abs(v-math.Sqrt2) > 1e-9 {
				t.Fatal(v)
			}
		}
	}
}
func TestContinuation(t *testing.T) {
	f := func(_ context.Context, p float64, x, r []float64) error { r[0] = x[0]*x[0] - p; return nil }
	x := []float64{1}
	s, e := Continue(context.Background(), x, 1, 100, f, nil, nil, ContinuationOptions{InitialStep: 99, Newton: NewtonOptions{MaxIterations: 4}})
	if e != nil || !s.Converged || s.Rejected == 0 || s.Parameter != 100 || math.Abs(x[0]-10) > 1e-9 {
		t.Fatal(x, s, e)
	}
	x[0] = 10
	s, e = Continue(context.Background(), x, 100, 1, f, nil, nil, ContinuationOptions{})
	if e != nil || !s.Converged || math.Abs(x[0]-1) > 1e-9 {
		t.Fatal(x, s, e)
	}
}
func TestNonlinearFailureLeavesAccepted(t *testing.T) {
	x := []float64{1}
	boom := errors.New("evaluation failed")
	f := func(_ context.Context, x, r []float64) error {
		if x[0] != 1 {
			return boom
		}
		r[0] = 1
		return nil
	}
	j := func(_ context.Context, _, a []float64) error { a[0] = 1; return nil }
	var w NewtonWorkspace
	_, e := w.Solve(context.Background(), x, f, j, nil, NewtonOptions{})
	if !errors.Is(e, boom) || x[0] != 1 {
		t.Fatal(x, e)
	}
}
