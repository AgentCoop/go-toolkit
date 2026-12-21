package roots

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestMethods(t *testing.T) {
	ctx := context.Background()
	f := func(_ context.Context, x float64) (float64, error) { return math.Cos(x) - x, nil }
	df := func(_ context.Context, x float64) (float64, error) { return -math.Sin(x) - 1, nil }
	want := .7390851332151607
	for _, solve := range []func() (Result, error){
		func() (Result, error) { return Bisection(ctx, f, 0, 1, Options{}) },
		func() (Result, error) { return Brent(ctx, f, 0, 1, Options{}) },
		func() (Result, error) { return Newton(ctx, f, df, 0, Options{}) },
		func() (Result, error) { return Secant(ctx, f, 0, 1, Options{}) },
		func() (Result, error) { return SafeguardedNewton(ctx, f, df, 0, 1, Options{}) },
	} {
		r, err := solve()
		if err != nil || !r.Converged || math.Abs(r.Root-want) > 2e-12 {
			t.Fatal(r, err)
		}
	}
}
func TestBracketAndFailures(t *testing.T) {
	ctx := context.Background()
	f := func(_ context.Context, x float64) (float64, error) { return x*x - 2, nil }
	if _, err := Brent(ctx, f, 2, 3, Options{}); !errors.Is(err, ErrNotBracketed) {
		t.Fatal(err)
	}
	r, err := Brent(ctx, f, 0, 2, Options{MaxIterations: 1})
	if !errors.Is(err, ErrNoConvergence) || r.Converged || !r.Bracketed {
		t.Fatal(r, err)
	}
	zero := func(context.Context, float64) (float64, error) { return 0, nil }
	if _, err := Newton(ctx, f, zero, 1, Options{}); !errors.Is(err, ErrZeroDerivative) {
		t.Fatal(err)
	}
	r, err = Brent(ctx, func(_ context.Context, x float64) (float64, error) { return x, nil }, -math.MaxFloat64, math.MaxFloat64, Options{})
	if err != nil || r.Root != 0 {
		t.Fatal(r, err)
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := Brent(c, f, 0, 2, Options{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	failure := errors.New("callback")
	if _, err := Bisection(ctx, func(context.Context, float64) (float64, error) { return 0, failure }, 0, 1, Options{}); !errors.Is(err, failure) {
		t.Fatal(err)
	}
}
func TestBrentFlatAndEndpoint(t *testing.T) {
	ctx := context.Background()
	for _, root := range []float64{-3, -.001, .123456, 3} {
		f := func(_ context.Context, x float64) (float64, error) { d := x - root; return d * d * d, nil }
		r, err := Brent(ctx, f, -4, 4, Options{MaxIterations: 200})
		if err != nil || math.Abs(r.Root-root) > 3e-12 {
			t.Fatal(root, r, err)
		}
	}
	r, err := Brent(ctx, func(_ context.Context, x float64) (float64, error) { return x - 1, nil }, 1, 2, Options{})
	if err != nil || r.Root != 1 || r.Evaluations != 1 {
		t.Fatal(r, err)
	}
}
