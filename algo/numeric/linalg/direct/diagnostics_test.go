package direct

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"testing"
)

func TestConditionDiagonal(t *testing.T) {
	ctx := context.Background()
	a := []float64{1e-5, 0, 0, 10}
	f, err := FactorDense(ctx, 2, a)
	if err != nil {
		t.Fatal(err)
	}
	for _, exact := range []bool{false, true} {
		est, err := EstimateDenseCondition(ctx, 2, a, f, ConditionOptions{Exact: exact})
		if err != nil || math.Abs(est.Condition/1e6-1) > 1e-12 || math.Abs(est.Reciprocal/1e-6-1) > 1e-12 {
			t.Fatal(est, err)
		}
	}
	p, v := cscMatrix(t, [][]float64{{1e-5, 0}, {0, 10}})
	sf, _ := FactorSparse(ctx, p, v, SparseOptions{})
	est, err := EstimateSparseCondition(ctx, p, v, sf, ConditionOptions{})
	if err != nil || math.Abs(est.Condition/1e6-1) > 1e-12 {
		t.Fatal(est, err)
	}
}
func TestComplexCondition(t *testing.T) {
	ctx := context.Background()
	a := []complex128{0, 1 + 2i, 3 - 1i, 2 + 1i}
	f, err := FactorDense(ctx, 2, a)
	if err != nil {
		t.Fatal(err)
	}
	exact, err := EstimateDenseCondition(ctx, 2, a, f, ConditionOptions{Exact: true})
	if err != nil {
		t.Fatal(err)
	}
	estimate, err := EstimateDenseCondition(ctx, 2, a, f, ConditionOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if estimate.Condition > exact.Condition*(1+1e-12) || estimate.Condition < exact.Condition*.5 {
		t.Fatal(estimate, exact)
	}
}
func TestRefinement(t *testing.T) {
	ctx := context.Background()
	a := []complex128{0, 2 + 1i, 3 - 2i, 1 - 1i}
	want := []complex128{3 - 1i, 1 + 2i}
	aa := [][]complex128{a[:2], a[2:]}
	b := testRHS(aa, want, NoTranspose)
	initial := []complex128{2.9 - 1i, 1.01 + 2i}
	copyInitial := slices.Clone(initial)
	p, v := cscMatrix(t, aa)
	df, err := FactorDense(ctx, 2, a)
	if err != nil {
		t.Fatal(err)
	}
	sf, err := FactorSparse(ctx, p, v, SparseOptions{})
	if err != nil {
		t.Fatal(err)
	}
	d, err := RefineDense(ctx, 2, a, b, df, initial, RefinementOptions{})
	if err != nil || !d.Converged || d.Iterations < 1 {
		t.Fatal(d, err)
	}
	s, err := RefineSparse(ctx, p, v, b, sf, initial, RefinementOptions{})
	if err != nil || !s.Converged {
		t.Fatal(s, err)
	}
	if !slices.Equal(initial, copyInitial) {
		t.Fatal("mutated initial")
	}
	for i, w := range want {
		if cmplx.Abs(d.X[i]-w) > 1e-12 || cmplx.Abs(s.X[i]-w) > 1e-12 {
			t.Fatal(d, s)
		}
	}
	ctx2, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := RefineDense(ctx2, 2, a, b, df, initial, RefinementOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

type zeroFactor struct{}

func (zeroFactor) Dimension() int                                      { return 1 }
func (zeroFactor) Solve(context.Context, []float64) ([]float64, error) { return []float64{0}, nil }
func (zeroFactor) SolveTranspose(ctx context.Context, b []float64) ([]float64, error) {
	return zeroFactor{}.Solve(ctx, b)
}
func (zeroFactor) SolveConjTranspose(ctx context.Context, b []float64) ([]float64, error) {
	return zeroFactor{}.Solve(ctx, b)
}
func TestRefinementStagnates(t *testing.T) {
	r, err := RefineDense(context.Background(), 1, []float64{1}, []float64{2}, zeroFactor{}, []float64{1}, RefinementOptions{})
	if err != nil || r.Converged || !r.Stagnated || r.X[0] != 1 {
		t.Fatal(r, err)
	}
}
