package nonlinear

import (
	"context"
	"errors"
	"go-toolkit/algo/numeric/linalg/direct"
	"math"
	"testing"
)

func TestNewtonDamped(t *testing.T) {
	var w NewtonWorkspace
	residual := func(_ context.Context, x, r []float64) error { r[0] = x[0]*x[0] - 2; return nil }
	jac := func(_ context.Context, x, j []float64) error { j[0] = 2 * x[0]; return nil }
	x := []float64{.1}
	stats, err := w.Solve(context.Background(), x, residual, jac, nil, NewtonOptions{})
	if err != nil || math.Abs(x[0]-math.Sqrt2) > 1e-10 || stats.Backtracks == 0 {
		t.Fatalf("x=%v stats=%+v err=%v", x, stats, err)
	}
	x[0] = 0
	if _, err = w.Solve(context.Background(), x, residual, jac, nil, NewtonOptions{}); !errors.Is(err, direct.ErrSingular) {
		t.Fatal(err)
	}
	if x[0] != 0 {
		t.Fatal("singular solve committed")
	}
	x[0] = .1
	if _, err = w.Solve(context.Background(), x, residual, jac, nil, NewtonOptions{MaxIterations: 1}); !errors.Is(err, ErrNoConvergence) {
		t.Fatal(err)
	}
}
