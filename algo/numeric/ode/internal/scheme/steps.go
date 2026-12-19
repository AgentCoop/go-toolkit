package scheme

import (
	"context"
	"math"
)

// Explicit is the reference storage-independent RK traversal. The update
// combines increments before adding the old state to preserve association.
func Explicit[V any](ctx context.Context, tab *Tableau, t, t1 float64, y, out, stage V, k []V, estimateBuf V, estimate bool, zero func(context.Context, V) error, axpy func(context.Context, V, V, float64) error, eval func(context.Context, float64, V, V) error, check func(context.Context, V) error) error {
	return ExplicitCombined(ctx, tab, t, t1, y, out, stage, k, estimateBuf, estimate,
		func(c context.Context, d V, inputs []V, weights, subtract []float64, h float64, base V, addBase bool) error {
			if err := zero(c, d); err != nil {
				return err
			}
			for j, b := range weights {
				if subtract != nil {
					b -= subtract[j]
				}
				if b != 0 {
					if err := axpy(c, d, inputs[j], h*b); err != nil {
						return err
					}
				}
			}
			if addBase {
				return axpy(c, d, base, 1)
			}
			return nil
		}, eval, check)
}

// ExplicitCombined shares the method traversal while allowing a backend to
// fuse the ordered weighted sum (optionally with a base state).
func ExplicitCombined[V any](ctx context.Context, tab *Tableau, t, t1 float64, y, out, stage V, k []V, estimateBuf V, estimate bool,
	combine func(context.Context, V, []V, []float64, []float64, float64, V, bool) error,
	eval func(context.Context, float64, V, V) error, check func(context.Context, V) error) error {
	h := t1 - t
	for i, c := range tab.C {
		if err := combine(ctx, stage, k[:i], tab.A[i], nil, h, y, true); err != nil {
			return err
		}
		ti := t + c*h
		if c == 1 {
			ti = t1
		}
		if err := eval(ctx, ti, stage, k[i]); err != nil {
			return err
		}
	}
	if err := combine(ctx, out, k, tab.B, nil, h, y, true); err != nil {
		return err
	}
	if estimate {
		if err := combine(ctx, estimateBuf, k, tab.B, tab.Low, h, y, false); err != nil {
			return err
		}
	}
	return check(ctx, out)
}

// Adaptive chooses the embedded estimate or step doubling. The fine state
// is retained without Richardson extrapolation, preserving stiff stability.
func Adaptive[V any](ctx context.Context, s Spec, t, t1 float64, y, next, coarse, half, estimate V, explicit func(context.Context, float64, float64, V, V, bool) error, single func(context.Context, float64, float64, V, V) error, difference func(context.Context, V, V, V, float64) error) error {
	if s.Table != nil && len(s.Table.Low) > 0 {
		return explicit(ctx, t, t1, y, next, true)
	}
	mid := t + (t1-t)*.5
	if mid == t || mid == t1 {
		return ErrStepUnderflow
	}
	if err := single(ctx, t, t1, y, coarse); err != nil {
		return err
	}
	if err := single(ctx, t, mid, y, half); err != nil {
		return err
	}
	if err := single(ctx, mid, t1, half, next); err != nil {
		return err
	}
	return difference(ctx, estimate, next, coarse, math.Exp2(float64(s.Order))-1)
}

// ImplicitFormula describes z - base - Gamma*f(Time,(1-Theta)*y+Theta*z).
// base=y+OldRHS*f(t,y)+History*(y-previous).
type ImplicitFormula struct{ Time, Theta, Gamma, OldRHS, History float64 }

func Implicit(method Method, t, t1, lastH float64) ImplicitFormula {
	h := t1 - t
	f := ImplicitFormula{Time: t1, Theta: 1, Gamma: h}
	switch method {
	case Trapezoidal:
		f.Gamma = h * .5
		f.OldRHS = f.Gamma
	case ImplicitMidpoint:
		f.Time = t + h*.5
		f.Theta = .5
	case BDF2:
		// Backward Euler startup, and restart when the variable step ratio is
		// too large. A shortened final interval uses the variable-ratio formula.
		if lastH > 0 {
			ratio := math.Abs(h) / lastH
			if ratio <= 2 {
				f.Gamma = h * ((1 + ratio) / (1 + 2*ratio))
				f.History = ratio * ratio / (1 + 2*ratio)
			}
		}
	}
	return f
}
