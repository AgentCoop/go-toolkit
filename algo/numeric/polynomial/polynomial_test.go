package polynomial

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"testing"
)

func TestArithmetic(t *testing.T) {
	c := []float64{1, 2, 3, 0}
	p, err := New(c)
	if err != nil {
		t.Fatal(err)
	}
	clear(c)
	if p.Degree() != 2 || p.Eval(2) != 17 {
		t.Fatal(p.Coefficients())
	}
	v, d := p.EvalDerivative(2)
	if v != 17 || d != 14 {
		t.Fatal(v, d)
	}
	q, _ := p.Derivative()
	if !slices.Equal(q.Coefficients(), []float64{2, 6}) {
		t.Fatal(q)
	}
	a, _ := q.Antiderivative(1)
	if !slices.Equal(a.Coefficients(), p.Coefficients()) {
		t.Fatal(a)
	}
	value, err := p.DefiniteIntegral(0, 1)
	if err != nil || value != 3 {
		t.Fatal(value, err)
	}
	product, err := p.Mul(q)
	if err != nil {
		t.Fatal(err)
	}
	quotient, remainder, err := product.DivMod(q)
	if err != nil || !remainder.IsZero() || !slices.Equal(quotient.Coefficients(), p.Coefficients()) {
		t.Fatal(quotient, remainder, err)
	}
	zero, err := p.Sub(p)
	if err != nil || !zero.IsZero() || zero.Degree() != -1 {
		t.Fatal(zero, err)
	}
	if _, _, err := p.DivMod(zero); !errors.Is(err, ErrDivisionByZero) {
		t.Fatal(err)
	}
}
func match(t *testing.T, got, want []complex128, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatal(got, want)
	}
	used := make([]bool, len(got))
	for _, w := range want {
		best := -1
		score := math.Inf(1)
		for i, r := range got {
			if used[i] {
				continue
			}
			e := cmplx.Abs(r-w) / max(1, cmplx.Abs(w))
			if e < score {
				best, score = i, e
			}
		}
		if best < 0 || score > tol {
			t.Fatal(got, want, score)
		}
		used[best] = true
	}
}
func TestRoots(t *testing.T) {
	ctx := context.Background()
	for _, want := range [][]complex128{{-3}, {1e-8, 1e8}, {1 + 2i, 1 - 2i}, {0, 0, -1, 2, 3, 1 + 2i, 1 - 2i}, {-2 + 3i, -1i, 1, 2, 3 - 2i}, {1, 1, 1, 1}} {
		p, err := FromRoots(want)
		if err != nil {
			t.Fatal(err)
		}
		r, err := p.Roots(ctx, RootOptions{})
		if err != nil || !r.Converged || r.MaxBackwardError > 1e-12 {
			t.Fatal(want, r, err)
		}
		tol := 1e-7
		if len(want) == 4 && want[0] == want[1] {
			tol = 1e-3
		}
		match(t, r.Roots, want, tol)
	}
	p, _ := New([]float64{1, 0, 1})
	r, err := p.Roots(ctx, RootOptions{})
	if err != nil {
		t.Fatal(err)
	}
	match(t, r.Roots, []complex128{1i, -1i}, 1e-12)
}
func TestRootsLimits(t *testing.T) {
	ctx := context.Background()
	p, _ := New([]float64{-2, 0, 0, 1})
	if r, err := p.Roots(ctx, RootOptions{MaxIterations: 1}); !errors.Is(err, ErrNoConvergence) || r.Converged {
		t.Fatal(r, err)
	}
	var z Polynomial[float64]
	if _, err := z.Roots(ctx, RootOptions{}); !errors.Is(err, ErrIndeterminate) {
		t.Fatal(err)
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := p.Roots(c, RootOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
