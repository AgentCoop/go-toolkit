// Package forward implements first-order forward-mode automatic differentiation.
package forward

import (
	"context"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/algo/numeric/differentiation/autodiff/rule"
	"go-toolkit/ds/matrix/dense"
	"math"
)

// Dual contains a primal value and a directional derivative (tangent).
type Dual struct{ Value, Tangent float64 }

func Variable(value, tangent float64) Dual { return Dual{value, tangent} }
func Constant(value float64) Dual          { return Dual{Value: value} }

// A zero tangent contributes zero even at an inactive singular derivative.
// Checked JVP/Jacobian reject nonfinite active values or tangents.
func term(partial, tangent float64) float64 {
	if tangent == 0 {
		return 0
	}
	return partial * tangent
}
func Unary(op rule.Unary, x Dual, parameter float64) Dual {
	v, d := rule.EvalUnary(op, x.Value, parameter)
	return Dual{v, term(d, x.Tangent)}
}
func Binary(op rule.Binary, x, y Dual) Dual {
	v, a, b := rule.EvalBinary(op, x.Value, y.Value)
	return Dual{v, term(a, x.Tangent) + term(b, y.Tangent)}
}
func Add(x, y Dual) Dual         { return Binary(rule.Add, x, y) }
func Sub(x, y Dual) Dual         { return Binary(rule.Sub, x, y) }
func Mul(x, y Dual) Dual         { return Binary(rule.Mul, x, y) }
func Div(x, y Dual) Dual         { return Binary(rule.Div, x, y) }
func Neg(x Dual) Dual            { return Unary(rule.Neg, x, 0) }
func Square(x Dual) Dual         { return Unary(rule.Square, x, 0) }
func Exp(x Dual) Dual            { return Unary(rule.Exp, x, 0) }
func Log(x Dual) Dual            { return Unary(rule.Log, x, 0) }
func Sqrt(x Dual) Dual           { return Unary(rule.Sqrt, x, 0) }
func Sin(x Dual) Dual            { return Unary(rule.Sin, x, 0) }
func Cos(x Dual) Dual            { return Unary(rule.Cos, x, 0) }
func Tanh(x Dual) Dual           { return Unary(rule.Tanh, x, 0) }
func Sigmoid(x Dual) Dual        { return Unary(rule.Sigmoid, x, 0) }
func ReLU(x Dual) Dual           { return Unary(rule.ReLU, x, 0) }
func Softplus(x Dual) Dual       { return Unary(rule.Softplus, x, 0) }
func Abs(x Dual) Dual            { return Unary(rule.Abs, x, 0) }
func Pow(x Dual, p float64) Dual { return Unary(rule.Pow, x, p) }
func Sum(xs ...Dual) Dual {
	var r Dual
	for _, x := range xs {
		r = Add(r, x)
	}
	return r
}

type Function func(context.Context, []Dual) ([]Dual, error)

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// JVP evaluates f(x) and J(x)*direction in one execution. The callback
// receives fresh input duals and must implement its numerical operations
// in dual arithmetic rather than extracting the primals.
func JVP(ctx context.Context, f Function, x, direction []float64) (values, tangents []float64, err error) {
	if ctx == nil {
		return nil, nil, autodiff.ErrContext
	}
	if f == nil || len(x) == 0 || len(x) != len(direction) {
		return nil, nil, autodiff.ErrDimension
	}
	if err = ctx.Err(); err != nil {
		return nil, nil, err
	}
	in := make([]Dual, len(x))
	for i, v := range x {
		if !finite(v) || !finite(direction[i]) {
			return nil, nil, autodiff.ErrNonFinite
		}
		in[i] = Variable(v, direction[i])
	}
	out, err := f(ctx, in)
	if err != nil {
		return nil, nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, nil, err
	}
	if len(out) == 0 {
		return nil, nil, autodiff.ErrDimension
	}
	values, tangents = make([]float64, len(out)), make([]float64, len(out))
	for i, v := range out {
		if !finite(v.Value) || !finite(v.Tangent) {
			return nil, nil, autodiff.ErrNonFinite
		}
		values[i], tangents[i] = v.Value, v.Tangent
	}
	return
}

// Jacobian evaluates f once per input coordinate. Rows are outputs, columns
// inputs. f must be deterministic and side-effect free across evaluations.
func Jacobian(ctx context.Context, f Function, x []float64) ([]float64, dense.Matrix[float64], error) {
	if ctx == nil {
		return nil, dense.Matrix[float64]{}, autodiff.ErrContext
	}
	if len(x) == 0 {
		return nil, dense.Matrix[float64]{}, autodiff.ErrDimension
	}
	seed := make([]float64, len(x))
	var jac dense.Matrix[float64]
	var values []float64
	for j := range x {
		seed[j] = 1
		v, d, err := JVP(ctx, f, x, seed)
		seed[j] = 0
		if err != nil {
			return nil, dense.Matrix[float64]{}, err
		}
		if j == 0 {
			values = v
			jac, err = dense.Zeros[float64](len(v), len(x))
			if err != nil {
				return nil, dense.Matrix[float64]{}, autodiff.ErrDimension
			}
		}
		if len(v) != len(values) {
			return nil, dense.Matrix[float64]{}, autodiff.ErrDimension
		}
		for i, t := range d {
			jac.Set(i, j, t)
		}
	}
	return values, jac, nil
}
