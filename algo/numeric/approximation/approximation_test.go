package approximation

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"testing"
)

func closeTo(t *testing.T, got, want, tol float64) {
	t.Helper()
	if math.IsNaN(got) || math.Abs(got-want) > tol {
		t.Fatalf("got %g want %g", got, want)
	}
}
func TestLeastSquares(t *testing.T) {
	c := context.Background()
	r, e := LeastSquares(c, 3, 2, []float64{1, 0, 1, 1, 1, 2}, []float64{1, 3, 5}, Options{})
	if e != nil || r.Rank != 2 {
		t.Fatal(r, e)
	}
	closeTo(t, r.Coefficients[0], 1, 1e-12)
	closeTo(t, r.Coefficients[1], 2, 1e-12)
	closeTo(t, r.ResidualNorm, 0, 1e-12)
	r, e = LeastSquares(c, 2, 2, []float64{1, 2, 2, 4}, []float64{3, 6}, Options{})
	if e != nil || r.Rank != 1 {
		t.Fatal(r, e)
	}
	closeTo(t, r.Coefficients[0], .6, 1e-12)
	closeTo(t, r.Coefficients[1], 1.2, 1e-12)
	r, e = LeastSquares(c, 1, 2, []float64{1, 1}, []float64{2}, Options{})
	if e != nil || r.Rank != 1 {
		t.Fatal(r, e)
	}
	closeTo(t, r.Coefficients[0], 1, 1e-12)
	closeTo(t, r.Coefficients[1], 1, 1e-12)
	r, e = LeastSquares(c, 2, 1, []float64{1, 1}, []float64{2, 100}, Options{Weights: []float64{1, 0}, Ridge: 1})
	if e != nil {
		t.Fatal(e)
	}
	closeTo(t, r.Coefficients[0], 1, 1e-12)
	closeTo(t, r.WeightedResidualNorm, 1, 1e-12)
	_, e = LeastSquares(c, 1, 2, []float64{1, 1}, []float64{2}, Options{RequireFullRank: true})
	if !errors.Is(e, ErrRankDeficient) {
		t.Fatal(e)
	}
}
func TestComplex(t *testing.T) {
	r, e := LeastSquares(context.Background(), 1, 2, []complex128{1 + 1i, 2}, []complex128{6}, Options{})
	if e != nil || r.Rank != 1 {
		t.Fatal(r, e)
	}
	if cmplx.Abs(r.Coefficients[0]-(1-1i)) > 1e-12 || cmplx.Abs(r.Coefficients[1]-2) > 1e-12 {
		t.Fatal(r)
	}
}
func TestPolynomialFit(t *testing.T) {
	x := []float64{1e9 - 2, 1e9 - 1, 1e9, 1e9 + 1, 1e9 + 2}
	y := make([]float64, len(x))
	for i, v := range x {
		z := v - 1e9
		y[i] = 3 + 2*z - z*z
	}
	p, e := FitPolynomial(context.Background(), x, y, 2, Options{})
	if e != nil || p.Rank != 3 {
		t.Fatal(p, e)
	}
	closeTo(t, p.Eval(1e9+.5), 3.75, 1e-12)
	p, e = FitPolynomial(context.Background(), []float64{2, 2, 2}, []float64{1, 2, 3}, 2, Options{})
	if e != nil || p.Rank != 1 {
		t.Fatal(p, e)
	}
	closeTo(t, p.Eval(2), 2, 1e-12)
}
func TestErrors(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, e := LeastSquares(ctx, 1, 1, []float64{1}, []float64{1}, Options{})
	if !errors.Is(e, context.Canceled) {
		t.Fatal(e)
	}
	_, e = LeastSquares(context.Background(), 1, 1, []float64{1}, []float64{1}, Options{Weights: []float64{-1}})
	if !errors.Is(e, ErrInvalidOptions) {
		t.Fatal(e)
	}
}
func BenchmarkPolynomialFit(b *testing.B) {
	x, y := make([]float64, 256), make([]float64, 256)
	for i := range x {
		x[i] = float64(i) / 255
		y[i] = math.Sin(x[i])
	}
	c := context.Background()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if _, e := FitPolynomial(c, x, y, 8, Options{}); e != nil {
			b.Fatal(e)
		}
	}
}
