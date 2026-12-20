// Package reverse implements scalar reverse-mode automatic differentiation.
package reverse

import (
	"context"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/algo/numeric/differentiation/autodiff/rule"
	"go-toolkit/algo/numeric/differentiation/autodiff/tape"
	"math"
)

type Value struct {
	id     tape.ID
	primal float64
}

func (v Value) Primal() float64 { return v.primal }

type record struct {
	active   bool
	partials []float64
}

// Tape records immutable scalar values and local partial derivatives.
// Zero value is usable; do not copy or use concurrently. Backward passes
// allocate independent adjoints, and do not accumulate across calls.
type Tape struct{ graph tape.Tape[record] }

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
func (t *Tape) leaf(v float64, active bool) (Value, error) {
	if !finite(v) {
		return Value{}, autodiff.ErrNonFinite
	}
	id, err := t.graph.Record(record{active: active})
	return Value{id, v}, err
}
func (t *Tape) Variable(v float64) (Value, error) { return t.leaf(v, true) }
func (t *Tape) Constant(v float64) (Value, error) { return t.leaf(v, false) }
func (t *Tape) Reset()                            { t.graph.Reset() }
func (t *Tape) Len() int                          { return t.graph.Len() }
func (t *Tape) Unary(op rule.Unary, x Value, p float64) (Value, error) {
	r, err := t.graph.Value(x.id)
	if err != nil {
		return Value{}, err
	}
	if op > rule.Pow {
		return Value{}, autodiff.ErrOperation
	}
	v, d := rule.EvalUnary(op, x.primal, p)
	if !finite(v) || r.active && !finite(d) {
		return Value{}, autodiff.ErrNonFinite
	}
	id, err := t.graph.Record(record{r.active, []float64{d}}, x.id)
	return Value{id, v}, err
}
func (t *Tape) Binary(op rule.Binary, x, y Value) (Value, error) {
	a, err := t.graph.Value(x.id)
	if err != nil {
		return Value{}, err
	}
	b, err := t.graph.Value(y.id)
	if err != nil {
		return Value{}, err
	}
	if op > rule.Div {
		return Value{}, autodiff.ErrOperation
	}
	v, dx, dy := rule.EvalBinary(op, x.primal, y.primal)
	if !finite(v) || a.active && !finite(dx) || b.active && !finite(dy) {
		return Value{}, autodiff.ErrNonFinite
	}
	id, err := t.graph.Record(record{a.active || b.active, []float64{dx, dy}}, x.id, y.id)
	return Value{id, v}, err
}
func (t *Tape) Add(x, y Value) (Value, error)         { return t.Binary(rule.Add, x, y) }
func (t *Tape) Sub(x, y Value) (Value, error)         { return t.Binary(rule.Sub, x, y) }
func (t *Tape) Mul(x, y Value) (Value, error)         { return t.Binary(rule.Mul, x, y) }
func (t *Tape) Div(x, y Value) (Value, error)         { return t.Binary(rule.Div, x, y) }
func (t *Tape) Neg(x Value) (Value, error)            { return t.Unary(rule.Neg, x, 0) }
func (t *Tape) Square(x Value) (Value, error)         { return t.Unary(rule.Square, x, 0) }
func (t *Tape) Exp(x Value) (Value, error)            { return t.Unary(rule.Exp, x, 0) }
func (t *Tape) Log(x Value) (Value, error)            { return t.Unary(rule.Log, x, 0) }
func (t *Tape) Sqrt(x Value) (Value, error)           { return t.Unary(rule.Sqrt, x, 0) }
func (t *Tape) Sin(x Value) (Value, error)            { return t.Unary(rule.Sin, x, 0) }
func (t *Tape) Cos(x Value) (Value, error)            { return t.Unary(rule.Cos, x, 0) }
func (t *Tape) Tanh(x Value) (Value, error)           { return t.Unary(rule.Tanh, x, 0) }
func (t *Tape) Sigmoid(x Value) (Value, error)        { return t.Unary(rule.Sigmoid, x, 0) }
func (t *Tape) ReLU(x Value) (Value, error)           { return t.Unary(rule.ReLU, x, 0) }
func (t *Tape) Softplus(x Value) (Value, error)       { return t.Unary(rule.Softplus, x, 0) }
func (t *Tape) Abs(x Value) (Value, error)            { return t.Unary(rule.Abs, x, 0) }
func (t *Tape) Pow(x Value, p float64) (Value, error) { return t.Unary(rule.Pow, x, p) }

// VJP returns seed^T*J with respect to the requested values, in order.
// Repeated outputs and operands accumulate contributions; disconnected
// inputs and constants return zero. Intermediate active values may be queried.
func (t *Tape) VJP(ctx context.Context, outputs []Value, seeds []float64, wrt ...Value) ([]float64, error) {
	if ctx == nil {
		return nil, autodiff.ErrContext
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(outputs) == 0 || len(outputs) != len(seeds) {
		return nil, autodiff.ErrDimension
	}
	ids := make([]tape.ID, len(outputs))
	adj := make(map[tape.ID]float64)
	for i, o := range outputs {
		r, err := t.graph.Value(o.id)
		if err != nil {
			return nil, err
		}
		if !finite(seeds[i]) {
			return nil, autodiff.ErrNonFinite
		}
		ids[i] = o.id
		if r.active {
			adj[o.id] += seeds[i]
			if !finite(adj[o.id]) {
				return nil, autodiff.ErrNonFinite
			}
		}
	}
	for _, v := range wrt {
		if !t.graph.Valid(v.id) {
			return nil, autodiff.ErrForeignValue
		}
	}
	order, err := t.graph.Reverse(ids...)
	if err != nil {
		return nil, err
	}
	for _, id := range order {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		g := adj[id]
		if g == 0 {
			continue
		}
		r, _ := t.graph.Value(id)
		parents, _ := t.graph.Parents(id)
		for i, p := range parents {
			pr, _ := t.graph.Value(p)
			if !pr.active {
				continue
			}
			adj[p] += g * r.partials[i]
			if !finite(adj[p]) {
				return nil, autodiff.ErrNonFinite
			}
		}
	}
	out := make([]float64, len(wrt))
	for i, v := range wrt {
		out[i] = adj[v.id]
	}
	return out, nil
}
func (t *Tape) Grad(ctx context.Context, output Value, wrt ...Value) ([]float64, error) {
	return t.VJP(ctx, []Value{output}, []float64{1}, wrt...)
}
