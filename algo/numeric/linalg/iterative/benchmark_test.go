package iterative_test

import (
	"context"
	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/linalg/iterative"
	"go-toolkit/algo/numeric/linalg/operator"
	"go-toolkit/algo/numeric/linalg/ordering"
	"go-toolkit/algo/numeric/linalg/preconditioner"
	"go-toolkit/ds/matrix/sparse/csc"
	"math"
	"testing"
)

func poisson(t testing.TB, side int) (*csc.Pattern, []float64, []float64, *operator.Sparse[float64]) {
	t.Helper()
	n := side * side
	coords := make([]csc.Coordinate, 0, 5*n)
	for i := 0; i < n; i++ {
		coords = append(coords, csc.Coordinate{Row: i, Col: i})
		if i%side > 0 {
			coords = append(coords, csc.Coordinate{Row: i - 1, Col: i})
		}
		if i%side < side-1 {
			coords = append(coords, csc.Coordinate{Row: i + 1, Col: i})
		}
		if i >= side {
			coords = append(coords, csc.Coordinate{Row: i - side, Col: i})
		}
		if i < n-side {
			coords = append(coords, csc.Coordinate{Row: i + side, Col: i})
		}
	}
	p, err := csc.NewPattern(n, n, coords)
	if err != nil {
		t.Fatal(err)
	}
	cp, ri := p.ColumnPointers(), p.RowIndices()
	v := make([]float64, p.NNZ())
	for j := 0; j < n; j++ {
		for k := cp[j]; k < cp[j+1]; k++ {
			v[k] = -1
			if ri[k] == j {
				v[k] = 4
			}
		}
	}
	a, err := operator.NewCSC(p, v)
	if err != nil {
		t.Fatal(err)
	}
	rhs := make([]float64, n)
	for i := range rhs {
		rhs[i] = 1
	}
	return p, v, rhs, a
}
func TestPoissonConvergence(t *testing.T) {
	ctx := context.Background()
	_, _, b, a := poisson(t, 20)
	ic, err := preconditioner.IC0(ctx, a.Matrix(), preconditioner.Options{})
	if err != nil {
		t.Fatal(err)
	}
	cg, err := iterative.CG(ctx, a, b, iterative.Options[float64]{RelativeTolerance: 1e-8})
	if err != nil {
		t.Fatal(err)
	}
	pcg, err := iterative.PCG(ctx, a, b, iterative.Options[float64]{RelativeTolerance: 1e-8, Preconditioner: ic})
	if err != nil {
		t.Fatal(err)
	}
	if pcg.Iterations >= cg.Iterations {
		t.Fatal(cg.Iterations, pcg.Iterations)
	}
	t.Logf("CG %d iterations; IC(0)-PCG %d", cg.Iterations, pcg.Iterations)
}
func BenchmarkPoisson(b *testing.B) {
	ctx := context.Background()
	p, v, rhs, a := poisson(b, 40)
	ic, err := preconditioner.IC0(ctx, a.Matrix(), preconditioner.Options{})
	if err != nil {
		b.Fatal(err)
	}
	ilu, err := preconditioner.ILU0(ctx, a.Matrix(), preconditioner.Options{})
	if err != nil {
		b.Fatal(err)
	}
	jac, err := preconditioner.Jacobi(ctx, a.Matrix(), preconditioner.Options{})
	if err != nil {
		b.Fatal(err)
	}
	plan, err := ordering.Analyze(ctx, p, ordering.Options{Method: ordering.MinimumDegree})
	if err != nil {
		b.Fatal(err)
	}
	f, err := direct.FactorSparseAnalyzed(ctx, plan, v, direct.SparseOptions{})
	if err != nil {
		b.Fatal(err)
	}
	reference, err := f.Solve(ctx, rhs)
	if err != nil {
		b.Fatal(err)
	}
	checked := func(b *testing.B, x []float64) {
		b.Helper()
		var norm, rnorm float64
		for i, v := range x {
			norm = math.Hypot(norm, v-reference[i])
			rnorm = math.Hypot(rnorm, reference[i])
		}
		if norm/rnorm > 1e-7 {
			b.Fatal("inaccurate solution", norm/rnorm)
		}
	}
	for _, c := range []struct {
		name   string
		method iterative.Method
		pre    operator.Operator[float64]
	}{
		{"CG", iterative.MethodCG, nil}, {"PCG_Jacobi", iterative.MethodCG, jac}, {"PCG_IC0", iterative.MethodCG, ic}, {"GMRES_ILU0", iterative.MethodGMRES, ilu}, {"BiCGSTAB_ILU0", iterative.MethodBiCGSTAB, ilu},
	} {
		b.Run(c.name, func(b *testing.B) {
			opt := iterative.Options[float64]{Method: c.method, Preconditioner: c.pre, RelativeTolerance: 1e-8, MaxIterations: 1000, Restart: 30}
			r, err := iterative.Solve(ctx, a, rhs, opt)
			if err != nil {
				b.Fatal(err)
			}
			checked(b, r.X)
			iterations := r.Iterations
			matvecs := r.MatrixProducts
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := iterative.Solve(ctx, a, rhs, opt); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(iterations), "iters/op")
			b.ReportMetric(float64(matvecs), "matvecs/op")
		})
	}
	b.Run("LU_reuse", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := f.Solve(ctx, rhs); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(f.NNZ()), "factor_entries")
	})
	b.Run("LU_factor_and_solve", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := direct.SolveSparseAnalyzed(ctx, plan, v, rhs, direct.SparseOptions{}); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(f.NNZ()), "factor_entries")
	})
	b.Run("IC0_setup_and_PCG", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			p, err := preconditioner.IC0(ctx, a.Matrix(), preconditioner.Options{})
			if err != nil {
				b.Fatal(err)
			}
			if _, err := iterative.PCG(ctx, a, rhs, iterative.Options[float64]{Preconditioner: p, RelativeTolerance: 1e-8}); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(ic.NNZ()), "factor_entries")
	})
}
