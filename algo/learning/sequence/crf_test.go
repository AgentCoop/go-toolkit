package sequence

import (
	"context"
	"go-toolkit/ds/matrix/dense"
	"math"
	"testing"
)

func TestCRFGradient(t *testing.T) {
	ctx := context.Background()
	l, err := layout(2, 2)
	if err != nil {
		t.Fatal(err)
	}
	w := make([]float64, l.size)
	for i := range w {
		w[i] = .07 * float64(i-4)
	}
	x, err := dense.New(3, 2, []float64{1, 2, -1, 3, 2, -2})
	if err != nil {
		t.Fatal(err)
	}
	objective := func(w, g []float64) float64 {
		m, err := l.model(w, []int{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		v, err := crfObjective(ctx, m, l, []dense.Matrix[float64]{x}, [][]int{{0, 1, 0}}, g)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	grad, tmp := make([]float64, l.size), make([]float64, l.size)
	objective(w, grad)
	for i, v := range w {
		eps := 1e-6
		w[i] = v + eps
		a := objective(w, tmp)
		w[i] = v - eps
		b := objective(w, tmp)
		w[i] = v
		got := (a - b) / (2 * eps)
		if math.Abs(got-grad[i]) > 1e-7 {
			t.Fatalf("gradient %d: numerical %.10g analytical %.10g", i, got, grad[i])
		}
	}
}
