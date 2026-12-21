package host

import (
	"context"
	"math"
	"math/cmplx"
	"testing"
)

func TestQRReusable(t *testing.T) {
	ctx := context.Background()
	a := []complex128{1 + 1i, 2, 2i, -1, 3, 1 - 2i, 1, 1}
	q, e := FactorQR(ctx, 4, 2, a, 0)
	if e != nil || q.Rank() != 2 {
		t.Fatal(q, e)
	}
	for _, want := range [][]complex128{{2 + 3i, -1i}, {-2, 1 + 2i}} {
		b := make([]complex128, 4)
		for i := range b {
			for j, v := range want {
				b[i] += a[i*2+j] * v
			}
		}
		x, e := q.Solve(ctx, b)
		if e != nil {
			t.Fatal(e)
		}
		for i := range x {
			if cmplx.Abs(x[i]-want[i]) > 1e-12 {
				t.Fatal(x, want)
			}
		}
	}
}
func TestQRMinimumNorm(t *testing.T) {
	q, e := FactorQR(context.Background(), 2, 3, []float64{1, 0, 1, 0, 1, 1}, 0)
	if e != nil || q.Rank() != 2 {
		t.Fatal(q, e)
	}
	x, e := q.Solve(context.Background(), []float64{1, 2})
	if e != nil {
		t.Fatal(e)
	}
	for i, v := range []float64{0, 1, 1} {
		if math.Abs(x[i]-v) > 1e-12 {
			t.Fatal(x)
		}
	}
}
func TestQRRankZero(t *testing.T) {
	q, e := FactorQR(context.Background(), 2, 2, []float64{0, 0, 0, 0}, 0)
	if e != nil || q.Rank() != 0 {
		t.Fatal(q, e)
	}
	x, e := q.Solve(context.Background(), []float64{1, 2})
	if e != nil || x[0] != 0 || x[1] != 0 {
		t.Fatal(x, e)
	}
}
