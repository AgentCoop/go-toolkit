package timestepping

import (
	"math"
	"testing"
)

func TestFactor(t *testing.T) {
	for _, q := range []float64{math.Inf(1), math.NaN(), -1} {
		if Factor(q, 3, false) != .2 {
			t.Fatal(q)
		}
	}
	if Factor(0, 5, true) != 5 || Factor(0, 5, false) != .5 || Factor(1, 5, true) > .91 || Factor(16, 3, false) > .5 {
		t.Fatal("factor bounds")
	}
	if Factor(.01, 5, true) <= Factor(.5, 5, true) {
		t.Fatal("nonmonotonic controller")
	}
}
