package nonlinear

import (
	"context"
	"go-toolkit/ds/matrix/sparse/csc"
	"math"
	"testing"
)

func TestSparseNewton(t *testing.T) {
	p, err := csc.NewPattern(2, 2, []csc.Coordinate{{Row: 0, Col: 0}, {Row: 1, Col: 1}})
	if err != nil {
		t.Fatal(err)
	}
	x := []float64{.1, 1}
	var w SparseWorkspace
	s, err := w.Solve(context.Background(), p, x, func(_ context.Context, x, r, j []float64) error {
		r[0] = x[0]*x[0] - 2
		r[1] = math.Exp(x[1]) - 3
		j[0] = 2 * x[0]
		j[1] = math.Exp(x[1])
		return nil
	}, nil, SparseNewtonOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(x[0]-math.Sqrt(2)) > 1e-9 || math.Abs(x[1]-math.Log(3)) > 1e-9 || s.Backtracks == 0 {
		t.Fatal(x, s)
	}
}
