package dae

import (
	"math"
	"testing"
)

func TestCoefficients(t *testing.T) {
	for _, c := range []struct {
		m                        Method
		h, prev, alpha, older, f float64
		order                    int
	}{
		{BackwardEuler, 2, 1, .5, 0, 0, 1}, {Trapezoidal, 2, 1, 1, 0, 1, 2}, {BDF2, 2, 2, .75, -.25, 0, 2}, {BDF2, 2, 4, 2. / 3, -1. / 12, 0, 2}, {BDF2, 2, 0, .5, 0, 0, 1}, {BDF2, 3, 1, 1. / 3, 0, 0, 1},
	} {
		got, err := Implicit(c.m, c.h, c.prev)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(got.Alpha-c.alpha) > 1e-12 || math.Abs(got.Older-c.older) > 1e-12 || got.PreviousStatic != c.f || got.Order != c.order {
			t.Fatalf("%v: %+v", c, got)
		}
	}
}
