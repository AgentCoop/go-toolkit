package nonlinear

import (
	"context"
	"errors"
	"go-toolkit/ds/matrix/sparse/csc"
	"math"
	"testing"
)

func TestSparseNewtonStepLimit(t *testing.T) {
	p, err := csc.NewPattern(1, 1, []csc.Coordinate{{Row: 0, Col: 0}})
	if err != nil {
		t.Fatal(err)
	}
	sys := func(_ context.Context, x, r, j []float64) error { r[0] = x[0] - 4; j[0] = 1; return nil }
	x := []float64{0}
	var w SparseWorkspace
	s, err := w.Solve(context.Background(), p, x, sys, nil, SparseNewtonOptions{StepLimit: func(current, correction []float64) float64 {
		if current[0] == 0 {
			if correction[0] != 4 {
				t.Fatalf("unscaled correction %v", correction)
			}
			return .25
		}
		return 1
	}})
	if err != nil || x[0] != 4 || s.LimitedSteps != 1 || s.Iterations != 2 {
		t.Fatal(x, s, err)
	}
	for _, bad := range []float64{0, -1, 1.1, math.NaN(), math.Inf(1)} {
		x[0] = 0
		_, err = w.Solve(context.Background(), p, x, sys, nil, SparseNewtonOptions{StepLimit: func(_, _ []float64) float64 { return bad }})
		if !errors.Is(err, ErrNonFinite) || x[0] != 0 {
			t.Fatal(bad, x, err)
		}
	}
}
