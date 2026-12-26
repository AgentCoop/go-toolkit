package host

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestCholesky(t *testing.T) {
	ctx := context.Background()
	a := []float64{4, 2, 2, 3}
	f, err := FactorCholesky(ctx, 2, a)
	if err != nil {
		t.Fatal(err)
	}
	close := func(a, b float64) {
		t.Helper()
		if math.Abs(a-b) > 1e-12 {
			t.Fatalf("got %g want %g", a, b)
		}
	}
	l := f.Lower()
	for i, v := range []float64{2, 0, 1, math.Sqrt(2)} {
		close(l[i], v)
	}
	close(f.LogDet(), math.Log(8))
	x, err := f.Solve(ctx, []float64{6, 5})
	if err != nil {
		t.Fatal(err)
	}
	close(x[0], 1)
	close(x[1], 1)
	y := []float64{2, 3}
	if err := f.Whiten(y, y); err != nil {
		t.Fatal(err)
	}
	close(y[0], 1)
	close(y[1], math.Sqrt(2))
	l[0] = 0
	close(f.Lower()[0], 2)
	for _, bad := range [][]float64{{1, 2, 2, 1}, {4, 3, 2, 4}, {0, 0, 0, 1}} {
		if _, err := FactorCholesky(ctx, 2, bad); !errors.Is(err, ErrNotPositiveDefinite) {
			t.Fatal(err)
		}
	}
}
