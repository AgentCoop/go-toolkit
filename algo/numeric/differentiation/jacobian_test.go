package differentiation

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestJacobian(t *testing.T) {
	var w JacobianWorkspace
	x := []float64{2, 3}
	fx := []float64{9, 6, 9}
	j := make([]float64, 6)
	f := func(_ context.Context, x, y []float64) error {
		y[0] = x[0]*x[0] + x[0] + x[1]
		y[1] = x[0] * x[1]
		y[2] = x[1] * x[1]
		return nil
	}
	if err := w.Forward(context.Background(), f, x, fx, j); err != nil {
		t.Fatal(err)
	}
	for i, v := range []float64{5, 1, 3, 2, 0, 6} {
		if math.Abs(j[i]-v) > 1e-6 {
			t.Fatalf("J=%v", j)
		}
	}
	if x[0] != 2 || x[1] != 3 || fx[0] != 9 {
		t.Fatal("inputs mutated")
	}
	stop := errors.New("stop")
	if err := w.Forward(context.Background(), func(context.Context, []float64, []float64) error { return stop }, x, fx, j); !errors.Is(err, stop) {
		t.Fatal(err)
	}
	if err := w.Forward(context.Background(), func(context.Context, []float64, []float64) error { return nil }, x, fx, j); !errors.Is(err, ErrNonFinite) {
		t.Fatal(err)
	}
}
