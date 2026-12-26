package probability

import (
	"math"
	"testing"
)

func TestLogSpace(t *testing.T) {
	eq := func(a, b float64) {
		t.Helper()
		if math.Abs(a-b) > 1e-11 || math.IsNaN(a) {
			t.Fatalf("got %g want %g", a, b)
		}
	}
	eq(LogSumExp([]float64{1000, 1000}), 1000+math.Log(2))
	eq(LogAddExp(-1000, -1000), -1000+math.Log(2))
	eq(LogAddExp(math.Inf(-1), 2), 2)
	if !math.IsInf(LogSumExp(nil), -1) || !math.IsInf(LogAddExp(math.Inf(1), math.Inf(1)), 1) || !math.IsNaN(LogSumExp([]float64{math.NaN()})) {
		t.Fatal("nonfinite handling")
	}
	eq(Sigmoid(1000), 1)
	eq(Sigmoid(-1000), 0)
	eq(Softplus(1000), 1000)
	eq(Digamma(1), -.5772156649015329)
	eq(Digamma(.5), -.5772156649015329-2*math.Log(2))
}
