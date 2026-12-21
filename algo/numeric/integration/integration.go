// Package integration provides scalar numerical quadrature on finite
// intervals, with explicit transformed improper integration.
package integration

import (
	"context"
	"errors"
	"math"
	"slices"

	"go-toolkit/ds/heap"
)

var (
	ErrInvalidOptions  = errors.New("integration: invalid function, interval or options")
	ErrNonFinite       = errors.New("integration: nonfinite integrand or intermediate")
	ErrEvaluationLimit = errors.New("integration: evaluation limit exceeded")
	ErrIntervalLimit   = errors.New("integration: interval limit exceeded")
	ErrRoundoff        = errors.New("integration: subdivision or extrapolation stagnated")
)

type Function func(context.Context, float64) (float64, error)
type Options struct {
	AbsoluteTolerance, RelativeTolerance float64
	MaxEvaluations, MaxIntervals         int
	// Breakpoints are strictly interior points in original coordinates.
	// Adaptive finite-interval methods start separate panels at these points.
	Breakpoints []float64
}
type Result struct {
	Value, AbsError        float64
	Evaluations, Intervals int
	Estimated, Converged   bool
}
type evaluator struct {
	ctx          context.Context
	f            Function
	limit, count int
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
func (e *evaluator) at(x float64) (float64, error) {
	if err := e.ctx.Err(); err != nil {
		return 0, err
	}
	if !finite(x) {
		return 0, ErrNonFinite
	}
	if e.limit > 0 && e.count >= e.limit {
		return 0, ErrEvaluationLimit
	}
	e.count++
	v, err := e.f(e.ctx, x)
	if err != nil {
		return 0, err
	}
	if err = e.ctx.Err(); err != nil {
		return 0, err
	}
	if !finite(v) {
		return 0, ErrNonFinite
	}
	return v, nil
}
func validate(ctx context.Context, f Function, a, b float64) error {
	if ctx == nil || f == nil || !finite(a) || !finite(b) || !finite(b-a) {
		return ErrInvalidOptions
	}
	return ctx.Err()
}
func defaults(o *Options) error {
	if !finite(o.AbsoluteTolerance) || !finite(o.RelativeTolerance) || o.AbsoluteTolerance < 0 || o.RelativeTolerance < 0 || o.MaxEvaluations < 0 || o.MaxIntervals < 0 {
		return ErrInvalidOptions
	}
	if o.AbsoluteTolerance == 0 && o.RelativeTolerance == 0 {
		o.AbsoluteTolerance = 1e-10
		o.RelativeTolerance = 1e-8
	}
	if o.MaxEvaluations == 0 {
		o.MaxEvaluations = 1_000_000
	}
	if o.MaxIntervals == 0 {
		o.MaxIntervals = 10_000
	}
	return nil
}
func mid(a, b float64) float64 { return a + (b-a)*.5 }

type compensated struct{ s, c float64 }

func (a *compensated) add(x float64) {
	t := a.s + x
	if math.Abs(a.s) >= math.Abs(x) {
		a.c += (a.s - t) + x
	} else {
		a.c += (x - t) + a.s
	}
	a.s = t
}
func (a compensated) value() float64 { return a.s + a.c }

type panel struct {
	a, b, value, err float64
	// Simpson samples are retained across subdivision.
	fa, fq, fm, ft, fb float64
}
type rule uint8

const (
	kronrod rule = iota
	simpson
)

func adaptive(ctx context.Context, f Function, a, b float64, o Options, kind rule) (out Result, err error) {
	if err = validate(ctx, f, a, b); err != nil {
		return
	}
	if err = defaults(&o); err != nil {
		return
	}
	sign := 1.
	if b < a {
		a, b = b, a
		sign = -1
	}
	if a == b {
		if len(o.Breakpoints) > 0 {
			return out, ErrInvalidOptions
		}
		out.Converged = true
		out.Estimated = true
		return
	}
	breaks := slices.Clone(o.Breakpoints)
	slices.Sort(breaks)
	for i, x := range breaks {
		if !finite(x) || x <= a || x >= b || i > 0 && x == breaks[i-1] {
			return out, ErrInvalidOptions
		}
	}
	if len(breaks) >= o.MaxIntervals {
		return out, ErrIntervalLimit
	}
	e := evaluator{ctx: ctx, f: f, limit: o.MaxEvaluations}
	defer func() { out.Evaluations = e.count }()
	out.Estimated = true
	h := heap.New(func(a, b panel) bool { return a.err > b.err || a.err == b.err && a.a < b.a })
	var sum, errors compensated
	left := a
	for _, right := range append(breaks, b) {
		p, er := firstPanel(&e, left, right, kind)
		if er != nil {
			return out, er
		}
		sum.add(p.value)
		errors.add(p.err)
		h.Insert(p)
		left = right
	}
	out.Intervals = h.Size()
	publish := func() error {
		out.Value = sign * sum.value()
		out.AbsError = max(0, errors.value())
		if !finite(out.Value) || !finite(out.AbsError) {
			return ErrNonFinite
		}
		return nil
	}
	for {
		if err = publish(); err != nil {
			return
		}
		tol := max(o.AbsoluteTolerance, o.RelativeTolerance*math.Abs(out.Value))
		if out.AbsError <= tol {
			out.Converged = true
			return
		}
		if err = ctx.Err(); err != nil {
			return
		}
		if out.Intervals >= o.MaxIntervals {
			return out, ErrIntervalLimit
		}
		p, _ := h.Extract()
		m := mid(p.a, p.b)
		if m == p.a || m == p.b {
			return out, ErrRoundoff
		}
		l, r, er := splitPanel(&e, p, kind)
		if er != nil {
			return out, er
		}
		sum.add(-p.value)
		sum.add(l.value)
		sum.add(r.value)
		errors.add(-p.err)
		errors.add(l.err)
		errors.add(r.err)
		h.Insert(l)
		h.Insert(r)
		out.Intervals++
	}
}

// GaussKronrod uses an adaptive embedded 7-point Gauss / 15-point Kronrod
// rule with open interior nodes. Panels with the largest estimated error
// are split first; the tolerance is applied to the global estimate.
func GaussKronrod(ctx context.Context, f Function, a, b float64, o Options) (Result, error) {
	return adaptive(ctx, f, a, b, o, kronrod)
}

// AdaptiveSimpson uses nested Simpson rules, Richardson correction, and
// reuses endpoint/midpoint evaluations as each interval is split.
func AdaptiveSimpson(ctx context.Context, f Function, a, b float64, o Options) (Result, error) {
	return adaptive(ctx, f, a, b, o, simpson)
}

// Integrate is the default adaptive Gauss-Kronrod quadrature.
func Integrate(ctx context.Context, f Function, a, b float64, o Options) (Result, error) {
	return GaussKronrod(ctx, f, a, b, o)
}

// Improper integrates an infinite half-line or whole real line by mapping
// open Gauss-Kronrod nodes on (0,1) to the original coordinates.
// Error estimates remain heuristic for singular or slowly decaying tails.
// Interior Breakpoints are not accepted for transformed intervals.
func Improper(ctx context.Context, f Function, a, b float64, o Options) (Result, error) {
	if ctx == nil || f == nil || math.IsNaN(a) || math.IsNaN(b) || a == b && (math.IsInf(a, 0) || math.IsInf(b, 0)) {
		return Result{}, ErrInvalidOptions
	}
	if finite(a) && finite(b) {
		return Integrate(ctx, f, a, b, o)
	}
	if len(o.Breakpoints) > 0 {
		return Result{}, ErrInvalidOptions
	}
	sign := 1.
	if b < a {
		a, b = b, a
		sign = -1
	}
	g := func(ctx context.Context, t float64) (float64, error) {
		var x, j float64
		switch {
		case math.IsInf(a, -1) && math.IsInf(b, 1):
			u := math.Pi * (t - .5)
			c := math.Cos(u)
			x = math.Tan(u)
			j = math.Pi / (c * c)
		case math.IsInf(b, 1):
			d := 1 - t
			x = a + t/d
			j = 1 / (d * d)
		case math.IsInf(a, -1):
			d := 1 - t
			x = b - t/d
			j = 1 / (d * d)
		default:
			return 0, ErrInvalidOptions
		}
		if !finite(x) || !finite(j) {
			return 0, ErrNonFinite
		}
		y, err := f(ctx, x)
		if err != nil {
			return 0, err
		}
		return y * j, nil
	}
	r, err := GaussKronrod(ctx, g, 0, 1, o)
	r.Value *= sign
	return r, err
}
