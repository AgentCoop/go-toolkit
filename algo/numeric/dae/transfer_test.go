package dae

import (
	"context"
	"math"
	"math/cmplx"
	"testing"
)

func TestTransfer(t *testing.T) {
	f, err := NewTransfer([]float64{1, 0, 0}, []float64{1, 2, 1})
	if err != nil {
		t.Fatal(err)
	}
	for _, freq := range []float64{0, .1, 1, 10} {
		got, err := f.Response(freq)
		w := complex(1, 2*math.Pi*freq)
		if err != nil || cmplx.Abs(got-1/(w*w)) > 1e-12 {
			t.Fatal(got, err)
		}
	}
	if f.Output(f.Equilibrium(3), 3) != 3 {
		t.Fatal("wrong equilibrium")
	}
	one, err := NewTransfer([]float64{1, 0}, []float64{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	form, err := Implicit(BackwardEuler, .25, 0)
	if err != nil {
		t.Fatal(err)
	}
	offset, gain, err := one.StepAffine(context.Background(), form, []float64{0}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(one.Output([]float64{offset[0] + gain[0]}, 1)-1./9) > 1e-12 {
		t.Fatal(offset, gain)
	}
	if _, err := NewTransfer([]float64{1, 0}, []float64{0, 1}); err == nil {
		t.Fatal("accepted zero DC denominator")
	}
}
