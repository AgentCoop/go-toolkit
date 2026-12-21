package nonlinear

import (
	"context"
	"errors"
	"math"
	"testing"

	"go-toolkit/algo/numeric/linalg/ordering"
	"go-toolkit/ds/matrix/sparse/csc"
)

func TestSparseNewtonSymbolicReuse(t *testing.T) {
	ctx := context.Background()
	p, _ := csc.NewPattern(2, 2, []csc.Coordinate{{Row: 0, Col: 0}, {Row: 1, Col: 0}, {Row: 0, Col: 1}, {Row: 1, Col: 1}})
	plan, err := ordering.Analyze(ctx, p, ordering.Options{Method: ordering.ColumnMinimumDegree})
	if err != nil {
		t.Fatal(err)
	}
	var w SparseWorkspace
	system := func(_ context.Context, x, r, j []float64) error {
		r[0] = x[0]*x[0] + x[1] - 3
		r[1] = x[0] + 2*x[1] - 4
		j[0] = 2 * x[0]
		j[1] = 1
		j[2] = 1
		j[3] = 2
		return nil
	}
	for _, guess := range [][]float64{{1, 1}, {2, 2}} {
		stats, err := w.Solve(ctx, p, guess, system, nil, SparseNewtonOptions{Symbolic: plan})
		if err != nil || math.Abs(guess[0]*guess[0]+guess[1]-3) > 1e-9 || math.Abs(guess[0]+2*guess[1]-4) > 1e-9 {
			t.Fatal(guess, stats, err)
		}
	}
	other, _ := csc.NewPattern(2, 2, []csc.Coordinate{{Row: 0, Col: 0}, {Row: 1, Col: 1}})
	if _, err := w.Solve(ctx, other, []float64{1, 1}, system, nil, SparseNewtonOptions{Symbolic: plan}); !errors.Is(err, ErrInvalidOptions) {
		t.Fatal(err)
	}
}
