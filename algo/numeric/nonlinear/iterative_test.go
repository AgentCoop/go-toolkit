package nonlinear

import (
	"context"
	"go-toolkit/algo/numeric/linalg/iterative"
	"go-toolkit/algo/numeric/linalg/operator"
	"go-toolkit/algo/numeric/linalg/preconditioner"
	"go-toolkit/ds/matrix/sparse/csc"
	"go-toolkit/ds/matrix/sparse/csr"
	"math"
	"testing"
)

func TestSparseNewtonKrylov(t *testing.T) {
	ctx := context.Background()
	p, _ := csc.NewPattern(2, 2, []csc.Coordinate{{Row: 0, Col: 0}, {Row: 1, Col: 0}, {Row: 0, Col: 1}, {Row: 1, Col: 1}})
	builds := 0
	linear := iterative.CSCLinearSolver(iterative.Options[float64]{Method: iterative.MethodGMRES, RelativeTolerance: 1e-12}, func(ctx context.Context, a *csr.Matrix[float64]) (operator.Operator[float64], error) {
		builds++
		return preconditioner.ILU0(ctx, a, preconditioner.Options{})
	})
	var w SparseWorkspace
	x := []float64{2, 2}
	stats, err := w.Solve(ctx, p, x, func(_ context.Context, x, r, j []float64) error {
		r[0] = x[0]*x[0] + x[1] - 3
		r[1] = x[0] + 2*x[1] - 4
		j[0] = 2 * x[0]
		j[1] = 1
		j[2] = 1
		j[3] = 2
		return nil
	}, nil, SparseNewtonOptions{LinearSolve: linear})
	if err != nil || math.Abs(x[0]*x[0]+x[1]-3) > 1e-9 || math.Abs(x[0]+2*x[1]-4) > 1e-9 || builds != stats.LinearSolves || builds < 2 {
		t.Fatal(x, stats, builds, err)
	}
}
