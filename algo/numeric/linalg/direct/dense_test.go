package direct

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestSolveInPlace(t *testing.T) {
	a := []float64{0, 2, 1, 1, 1, 0, 2, 0, 1}
	b := []float64{7, 3, 5}
	if err := SolveInPlace(context.Background(), 3, a, b); err != nil {
		t.Fatal(err)
	}
	for i, w := range []float64{1, 2, 3} {
		if math.Abs(b[i]-w) > 1e-12 {
			t.Fatalf("x=%v", b)
		}
	}
}
func TestSolveErrors(t *testing.T) {
	ctx := context.Background()
	if err := SolveInPlace(ctx, 2, []float64{1, 2, 2, 4}, []float64{1, 2}); !errors.Is(err, ErrSingular) {
		t.Fatal(err)
	}
	if err := SolveInPlace(ctx, 2, []float64{1}, []float64{1}); !errors.Is(err, ErrDimension) {
		t.Fatal(err)
	}
	if err := SolveInPlace(ctx, 1, []float64{math.NaN()}, []float64{1}); !errors.Is(err, ErrNonFinite) {
		t.Fatal(err)
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	if err := SolveInPlace(c, 1, []float64{1}, []float64{1}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
