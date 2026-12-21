package nonlinear

import (
	"context"
	"math"
	"testing"
)

func TestLMExponential(t *testing.T) {
	f := func(_ context.Context, x, r []float64) error {
		for i := range r {
			z := float64(i) / float64(len(r)-1)
			r[i] = x[0]*math.Exp(x[1]*z) - 3*math.Exp(-2*z)
		}
		return nil
	}
	for _, analytic := range []bool{false, true} {
		var j Function
		if analytic {
			j = func(_ context.Context, x, a []float64) error {
				m := len(a) / 2
				for i := 0; i < m; i++ {
					z := float64(i) / float64(m-1)
					v := math.Exp(x[1] * z)
					a[2*i] = v
					a[2*i+1] = x[0] * z * v
				}
				return nil
			}
		}
		x := []float64{1, 0}
		var w LMWorkspace
		r, e := w.Solve(context.Background(), x, 30, f, j, LMOptions{})
		if e != nil || !r.Converged || r.ResidualNorm > 1e-8 || math.Abs(x[0]-3) > 1e-8 || math.Abs(x[1]+2) > 1e-8 {
			t.Fatal(x, r, e)
		}
	}
}
func TestLMNonzeroResidual(t *testing.T) {
	f := func(_ context.Context, x, r []float64) error { r[0] = x[0] - 1; r[1] = x[0] - 3; return nil }
	j := func(_ context.Context, x, a []float64) error { a[0] = 1; a[1] = 1; return nil }
	x := []float64{0}
	var w LMWorkspace
	r, e := w.Solve(context.Background(), x, 2, f, j, LMOptions{})
	if e != nil || !r.Converged || math.Abs(x[0]-2) > 1e-8 || math.Abs(r.ResidualNorm-math.Sqrt2) > 1e-8 {
		t.Fatal(x, r, e)
	}
}
