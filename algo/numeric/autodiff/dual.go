// Package autodiff implements sparse forward-mode automatic differentiation.
package autodiff

import "math"

// Derivative is one component of the gradient.
type Derivative struct {
	Index int
	Value float64
}

// Dual is a scalar with a sparse gradient. Operations do not mutate operands.
// Gradients are sorted by Index, unique and omit exact zero components.
type Dual struct {
	Value    float64
	gradient []Derivative
}

func Constant(v float64) Dual            { return Dual{Value: v} }
func Variable(v float64, index int) Dual { return Dual{Value: v, gradient: []Derivative{{index, 1}}} }
func (a Dual) Gradient() []Derivative    { return append([]Derivative(nil), a.gradient...) }

// Range visits the gradient without allocating.
func (a Dual) Range(f func(Derivative)) {
	for _, d := range a.gradient {
		f(d)
	}
}
func (a Dual) IsConstant() bool { return len(a.gradient) == 0 }
func (a Dual) Finite() bool {
	if math.IsNaN(a.Value) || math.IsInf(a.Value, 0) {
		return false
	}
	for _, d := range a.gradient {
		if math.IsNaN(d.Value) || math.IsInf(d.Value, 0) {
			return false
		}
	}
	return true
}

// Chain applies a scalar function with its derivative at a.Value.
func (a Dual) Chain(v, derivative float64) Dual {
	r := Constant(v)
	for _, d := range a.gradient {
		if x := d.Value * derivative; x != 0 {
			r.gradient = append(r.gradient, Derivative{d.Index, x})
		}
	}
	return r
}

// Combine applies the two partial derivatives of a binary scalar function.
func Combine(a, b Dual, v, da, db float64) Dual {
	r := Dual{Value: v}
	i, j := 0, 0
	for i < len(a.gradient) || j < len(b.gradient) {
		var d Derivative
		switch {
		case j == len(b.gradient) || (i < len(a.gradient) && a.gradient[i].Index < b.gradient[j].Index):
			d = a.gradient[i]
			d.Value *= da
			i++
		case i == len(a.gradient) || b.gradient[j].Index < a.gradient[i].Index:
			d = b.gradient[j]
			d.Value *= db
			j++
		default:
			d = Derivative{a.gradient[i].Index, a.gradient[i].Value*da + b.gradient[j].Value*db}
			i++
			j++
		}
		if d.Value != 0 {
			r.gradient = append(r.gradient, d)
		}
	}
	return r
}
func (a Dual) Add(b Dual) Dual { return Combine(a, b, a.Value+b.Value, 1, 1) }
func (a Dual) Sub(b Dual) Dual { return Combine(a, b, a.Value-b.Value, 1, -1) }
func (a Dual) Mul(b Dual) Dual { return Combine(a, b, a.Value*b.Value, b.Value, a.Value) }
func (a Dual) Div(b Dual) Dual {
	v := a.Value / b.Value
	return Combine(a, b, v, 1/b.Value, -v/b.Value)
}
func (a Dual) Scale(s float64) Dual { return a.Chain(a.Value*s, s) }
func (a Dual) Exp() Dual            { v := math.Exp(a.Value); return a.Chain(v, v) }
func (a Dual) Expm1() Dual          { return a.Chain(math.Expm1(a.Value), math.Exp(a.Value)) }
func (a Dual) Pow(b Dual) Dual {
	v := math.Pow(a.Value, b.Value)
	da := 0.
	db := 0.
	if !a.IsConstant() && b.Value != 0 {
		da = b.Value * math.Pow(a.Value, b.Value-1)
	}
	if !b.IsConstant() && !(a.IsConstant() && a.Value == 0 && b.Value > 0) {
		db = v * math.Log(a.Value)
	}
	return Combine(a, b, v, da, db)
}
