package interpolation

import "testing"

func TestLinear(t *testing.T) {
	x, y := []float64{0, 1, 2}, []float64{0, 2, 6}
	a, err := NewLinear(x, y)
	if err != nil {
		t.Fatal(err)
	}
	x[1] = 100
	y[1] = 100
	for _, c := range []struct{ x, y, dy float64 }{{-1, 0, 0}, {0, 0, 2}, {.5, 1, 2}, {1, 2, 4}, {1.5, 4, 4}, {2, 6, 0}, {3, 6, 0}} {
		v, d := a.ValueSlope(c.x)
		if v != c.y || d != c.dy {
			t.Fatal(c, v, d)
		}
	}
	if _, err := NewLinear([]float64{0, 0}, []float64{1, 2}); err == nil {
		t.Fatal("accepted duplicate knot")
	}
}
