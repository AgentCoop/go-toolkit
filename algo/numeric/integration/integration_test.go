package integration

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestAdaptive(t *testing.T) {
	ctx := context.Background()
	f := func(_ context.Context, x float64) (float64, error) { return math.Exp(x), nil }
	for _, method := range []func(context.Context, Function, float64, float64, Options) (Result, error){GaussKronrod, AdaptiveSimpson, Romberg} {
		r, err := method(ctx, f, 1, 0, Options{AbsoluteTolerance: 1e-11, RelativeTolerance: 1e-11})
		if err != nil || !r.Converged || math.Abs(r.Value-(1-math.E)) > 1e-10 {
			t.Fatal(r, err)
		}
	}
}
func TestFixed(t *testing.T) {
	ctx := context.Background()
	f := func(_ context.Context, x float64) (float64, error) { return x * x * x, nil }
	r, err := Composite(ctx, f, 0, 2, 10, Simpson)
	if err != nil || math.Abs(r.Value-4) > 1e-12 || r.Evaluations != 11 {
		t.Fatal(r, err)
	}
	for _, n := range []int{1, 2, 3, 8, 32} {
		f := func(_ context.Context, x float64) (float64, error) { return math.Pow(x, float64(2*n-2)), nil }
		r, err := GaussLegendre(ctx, f, -1, 1, n)
		if err != nil || r.Evaluations != n || math.Abs(r.Value-2/float64(2*n-1)) > 1e-11 {
			t.Fatal(n, r, err)
		}
	}
}
func TestImproperAndBreakpoints(t *testing.T) {
	ctx := context.Background()
	r, err := Improper(ctx, func(_ context.Context, x float64) (float64, error) { return math.Exp(-x * x), nil }, math.Inf(-1), math.Inf(1), Options{})
	if err != nil || math.Abs(r.Value-math.Sqrt(math.Pi)) > 1e-8 {
		t.Fatal(r, err)
	}
	r, err = Improper(ctx, func(_ context.Context, x float64) (float64, error) { return math.Exp(-x), nil }, 0, math.Inf(1), Options{})
	if err != nil || math.Abs(r.Value-1) > 1e-8 {
		t.Fatal(r, err)
	}
	r, err = Integrate(ctx, func(_ context.Context, x float64) (float64, error) {
		if x < .3 {
			return 1, nil
		}
		return 2, nil
	}, 0, 1, Options{Breakpoints: []float64{.3}})
	if err != nil || math.Abs(r.Value-1.7) > 1e-12 || r.Intervals != 2 {
		t.Fatal(r, err)
	}
	r, err = Integrate(ctx, func(_ context.Context, x float64) (float64, error) { return 1 / math.Sqrt(x), nil }, 0, 1, Options{RelativeTolerance: 1e-8})
	if err != nil || math.Abs(r.Value-2) > 3e-8 {
		t.Fatal(r, err)
	}
}
func TestLimits(t *testing.T) {
	ctx := context.Background()
	f := func(_ context.Context, x float64) (float64, error) { return math.Sqrt(x), nil }
	if r, err := Integrate(ctx, f, 0, 1, Options{MaxEvaluations: 15, AbsoluteTolerance: 1e-16}); !errors.Is(err, ErrEvaluationLimit) || r.Converged || r.Evaluations != 15 {
		t.Fatal(r, err)
	}
	if _, err := Integrate(ctx, f, 0, 1, Options{Breakpoints: []float64{.2, .2}}); !errors.Is(err, ErrInvalidOptions) {
		t.Fatal(err)
	}
	if _, err := Composite(ctx, f, 0, 1, 3, Simpson); !errors.Is(err, ErrInvalidOptions) {
		t.Fatal(err)
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := Integrate(c, f, 0, 1, Options{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err := Integrate(ctx, func(context.Context, float64) (float64, error) { return math.NaN(), nil }, 0, 1, Options{}); !errors.Is(err, ErrNonFinite) {
		t.Fatal(err)
	}
}
