package autodiff

import (
	"math"
	"reflect"
	"testing"
)

func TestSparseChainRule(t *testing.T) {
	x, y := Variable(2, 7), Variable(3, 2)
	z := x.Mul(y).Add(x.Pow(Constant(2))).Sub(y)
	if z.Value != 7 {
		t.Fatal(z.Value)
	}
	if !reflect.DeepEqual(z.Gradient(), []Derivative{{2, 1}, {7, 7}}) {
		t.Fatal(z.Gradient())
	}
	if !x.Sub(x).IsConstant() {
		t.Fatal("cancelled gradient retained")
	}
	g := z.Gradient()
	g[0].Value = 99
	if z.Gradient()[0].Value != 1 {
		t.Fatal("gradient mutated")
	}
	v := x.Exp().Div(y)
	if math.Abs(v.Gradient()[1].Value-math.Exp(2)/3) > 1e-12 {
		t.Fatal(v.Gradient())
	}
	if Constant(math.Inf(1)).Finite() {
		t.Fatal("infinity")
	}
}
