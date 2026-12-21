// Package roots finds zeros of real scalar functions. Bracketing methods
// require continuity and opposite signs (or an endpoint root).
package roots

import (
	"context"
	"errors"
	"math"
)

var (
	ErrInvalidOptions = errors.New("roots: invalid function, interval or options")
	ErrNonFinite      = errors.New("roots: nonfinite function value or iterate")
	ErrNotBracketed   = errors.New("roots: interval does not bracket a root")
	ErrNoConvergence  = errors.New("roots: iteration limit reached")
	ErrStagnation     = errors.New("roots: iteration stagnated without residual convergence")
	ErrZeroDerivative = errors.New("roots: zero derivative or secant slope")
)

type Function func(context.Context, float64) (float64, error)
type Options struct {
	// Absolute and relative tolerances in the independent variable.
	XTolerance, RelativeXTolerance float64
	// FTolerance enables early residual convergence. Open methods default to
	// 1e-12; bracketing methods default to exact zero or interval convergence.
	FTolerance    float64
	MaxIterations int
}
type Reason string

const (
	Residual       Reason = "residual"
	Interval       Reason = "interval"
	IterationLimit Reason = "iteration_limit"
	Stagnation     Reason = "stagnation"
	Failure        Reason = "failure"
)

type Result struct {
	Root, Value                                    float64
	Iterations, Evaluations, DerivativeEvaluations int
	Converged                                      bool
	Reason                                         Reason
	// Lower and Upper are meaningful only when Bracketed is true.
	Lower, Upper float64
	Bracketed    bool
}

type state struct {
	ctx context.Context
	f   Function
	o   Options
	r   Result
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }
func configure(ctx context.Context, f Function, o Options, open bool) (*state, error) {
	if ctx == nil || f == nil || !finite(o.XTolerance) || !finite(o.RelativeXTolerance) || !finite(o.FTolerance) || o.XTolerance < 0 || o.RelativeXTolerance < 0 || o.FTolerance < 0 || o.MaxIterations < 0 {
		return nil, ErrInvalidOptions
	}
	if o.XTolerance == 0 && o.RelativeXTolerance == 0 {
		o.XTolerance = 1e-12
		o.RelativeXTolerance = 8 * (math.Nextafter(1, 2) - 1)
	}
	if open && o.FTolerance == 0 {
		o.FTolerance = 1e-12
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 100
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &state{ctx: ctx, f: f, o: o, r: Result{Reason: Failure}}, nil
}
func (s *state) eval(x float64) (float64, error) {
	if err := s.ctx.Err(); err != nil {
		return 0, err
	}
	if !finite(x) {
		return 0, ErrNonFinite
	}
	s.r.Evaluations++
	y, err := s.f(s.ctx, x)
	if err != nil {
		return 0, err
	}
	if err := s.ctx.Err(); err != nil {
		return 0, err
	}
	if !finite(y) {
		return 0, ErrNonFinite
	}
	return y, nil
}
func (s *state) derivative(df Function, x float64) (float64, error) {
	if err := s.ctx.Err(); err != nil {
		return 0, err
	}
	s.r.DerivativeEvaluations++
	v, err := df(s.ctx, x)
	if err != nil {
		return 0, err
	}
	if err := s.ctx.Err(); err != nil {
		return 0, err
	}
	if !finite(v) {
		return 0, ErrNonFinite
	}
	return v, nil
}
func (s *state) xtol(a, b float64) float64 {
	return max(s.o.XTolerance, s.o.RelativeXTolerance*max(math.Abs(a), math.Abs(b)))
}
func (s *state) residual(y float64) bool { return math.Abs(y) <= s.o.FTolerance }
func (s *state) set(x, y float64)        { s.r.Root = x; s.r.Value = y }
func (s *state) bracket(a, fa, b, fb float64) {
	s.r.Bracketed = true
	s.r.Lower = min(a, b)
	s.r.Upper = max(a, b)
	if math.Abs(fa) < math.Abs(fb) {
		s.set(a, fa)
	} else {
		s.set(b, fb)
	}
}
func (s *state) done(reason Reason) (Result, error) {
	s.r.Converged = true
	s.r.Reason = reason
	return s.r, nil
}
func (s *state) limit() (Result, error)    { s.r.Reason = IterationLimit; return s.r, ErrNoConvergence }
func (s *state) stagnate() (Result, error) { s.r.Reason = Stagnation; return s.r, ErrStagnation }
func signDiff(a, b float64) bool           { return math.Signbit(a) != math.Signbit(b) }
func midpoint(a, b float64) float64 {
	// Avoid overflow for intervals spanning opposite, very large endpoints.
	if signDiff(a, b) {
		return a/2 + b/2
	}
	return a + (b-a)/2
}
func inside(x, a, b float64) bool { return finite(x) && x > min(a, b) && x < max(a, b) }
func (s *state) interval(a, b float64) bool {
	m := midpoint(a, b)
	return m == a || m == b || math.Abs(b-a) <= s.xtol(a, b)
}
func (s *state) startBracket(a, b float64) (float64, float64, error) {
	if !finite(a) || !finite(b) || a > b {
		return 0, 0, ErrInvalidOptions
	}
	fa, err := s.eval(a)
	if err != nil {
		return 0, 0, err
	}
	if s.residual(fa) {
		s.set(a, fa)
		if fa == 0 {
			s.bracket(a, fa, a, fa)
		}
		return fa, fa, nil
	}
	fb, err := s.eval(b)
	if err != nil {
		return fa, 0, err
	}
	s.set(b, fb)
	if s.residual(fb) {
		if fb == 0 {
			s.bracket(b, fb, b, fb)
		} else if a < b && signDiff(fa, fb) {
			s.r.Bracketed = true
			s.r.Lower, s.r.Upper = a, b
		}
		return fb, fb, nil
	}
	if a == b || !signDiff(fa, fb) {
		return fa, fb, ErrNotBracketed
	}
	s.bracket(a, fa, b, fb)
	return fa, fb, nil
}

// Bisection halves a sign-changing bracket until either the requested
// interval accuracy or a function-value tolerance is met.
func Bisection(ctx context.Context, f Function, a, b float64, o Options) (Result, error) {
	s, err := configure(ctx, f, o, false)
	if err != nil {
		return Result{}, err
	}
	fa, fb, err := s.startBracket(a, b)
	if err != nil {
		return s.r, err
	}
	if s.residual(s.r.Value) {
		return s.done(Residual)
	}
	for s.r.Iterations < s.o.MaxIterations {
		if s.interval(a, b) {
			return s.done(Interval)
		}
		x := midpoint(a, b)
		fx, err := s.eval(x)
		if err != nil {
			return s.r, err
		}
		s.r.Iterations++
		if s.residual(fx) {
			s.set(x, fx)
			if fx == 0 {
				s.bracket(x, fx, x, fx)
			}
			return s.done(Residual)
		}
		if signDiff(fa, fx) {
			b, fb = x, fx
		} else {
			a, fa = x, fx
		}
		s.bracket(a, fa, b, fb)
	}
	if s.interval(a, b) {
		return s.done(Interval)
	}
	return s.limit()
}

// Brent combines a sign-changing bracket with inverse quadratic
// interpolation, secant steps and bisection. Every accepted interpolation
// step remains inside the bracket and must meet shrinkage safeguards.
func Brent(ctx context.Context, f Function, a, b float64, o Options) (Result, error) {
	s, err := configure(ctx, f, o, false)
	if err != nil {
		return Result{}, err
	}
	fa, fb, err := s.startBracket(a, b)
	if err != nil {
		return s.r, err
	}
	if s.residual(s.r.Value) {
		return s.done(Residual)
	}
	if math.Abs(fa) < math.Abs(fb) {
		a, b = b, a
		fa, fb = fb, fa
	}
	c, fc := a, fa
	d := c
	bisected := true
	for s.r.Iterations < s.o.MaxIterations {
		if s.interval(a, b) {
			return s.done(Interval)
		}
		// Scale residual values for the interpolation formula; b is the best
		// endpoint. Invalid/nonfinite proposals are safely bisected.
		scale := max(math.Abs(fa), math.Abs(fb), math.Abs(fc))
		u, v, w := fa/scale, fb/scale, fc/scale
		var x float64
		if u != w && v != w && u != v {
			x = a*(v/(u-v))*(w/(u-w)) + b*(u/(v-u))*(w/(v-w)) + c*(u/(w-u))*(v/(w-v))
		} else {
			x = b - (b-a)*(v/(v-u))
		}
		bound := midpoint(a, midpoint(a, b))
		tol := s.xtol(a, b)
		if !inside(x, bound, b) || (bisected && math.Abs(x-b) >= math.Abs(b-c)/2) || (!bisected && math.Abs(x-b) >= math.Abs(c-d)/2) ||
			(bisected && math.Abs(b-c) <= tol) || (!bisected && math.Abs(c-d) <= tol) {
			x = midpoint(a, b)
			bisected = true
		} else {
			bisected = false
		}
		if !inside(x, a, b) {
			x = midpoint(a, b)
			bisected = true
		}
		fx, err := s.eval(x)
		if err != nil {
			return s.r, err
		}
		s.r.Iterations++
		if s.residual(fx) {
			s.set(x, fx)
			if fx == 0 {
				s.bracket(x, fx, x, fx)
			}
			return s.done(Residual)
		}
		d, c, fc = c, b, fb
		if signDiff(fa, fx) {
			b, fb = x, fx
		} else {
			a, fa = x, fx
		}
		if math.Abs(fa) < math.Abs(fb) {
			a, b = b, a
			fa, fb = fb, fa
		}
		s.bracket(a, fa, b, fb)
	}
	if s.interval(a, b) {
		return s.done(Interval)
	}
	return s.limit()
}

// Newton is the open Newton-Raphson method with an analytic derivative.
// A small step alone is not convergence; the residual must satisfy FTolerance.
func Newton(ctx context.Context, f, df Function, x float64, o Options) (Result, error) {
	s, err := configure(ctx, f, o, true)
	if err != nil {
		return Result{}, err
	}
	if df == nil || !finite(x) {
		return s.r, ErrInvalidOptions
	}
	fx, err := s.eval(x)
	if err != nil {
		return s.r, err
	}
	s.set(x, fx)
	for s.r.Iterations < s.o.MaxIterations {
		if s.residual(fx) {
			return s.done(Residual)
		}
		d, err := s.derivative(df, x)
		if err != nil {
			return s.r, err
		}
		if d == 0 {
			return s.r, ErrZeroDerivative
		}
		next := x - fx/d
		if !finite(next) {
			return s.r, ErrNonFinite
		}
		if next == x {
			return s.stagnate()
		}
		val, err := s.eval(next)
		if err != nil {
			return s.r, err
		}
		s.r.Iterations++
		s.set(next, val)
		if s.residual(val) {
			return s.done(Residual)
		}
		if math.Abs(next-x) <= s.xtol(x, next) {
			return s.stagnate()
		}
		x, fx = next, val
	}
	return s.limit()
}

// Secant is the derivative-free open secant method. It requires a residual
// convergence test, and returns explicitly on a zero secant slope.
func Secant(ctx context.Context, f Function, x0, x1 float64, o Options) (Result, error) {
	s, err := configure(ctx, f, o, true)
	if err != nil {
		return Result{}, err
	}
	if !finite(x0) || !finite(x1) || x0 == x1 {
		return s.r, ErrInvalidOptions
	}
	f0, err := s.eval(x0)
	if err != nil {
		return s.r, err
	}
	s.set(x0, f0)
	if s.residual(f0) {
		return s.done(Residual)
	}
	f1, err := s.eval(x1)
	if err != nil {
		return s.r, err
	}
	s.set(x1, f1)
	for s.r.Iterations < s.o.MaxIterations {
		if s.residual(f1) {
			return s.done(Residual)
		}
		scale := max(math.Abs(f0), math.Abs(f1))
		u, v := f0/scale, f1/scale
		if u == v {
			return s.r, ErrZeroDerivative
		}
		next := x1 - (x1-x0)*(v/(v-u))
		if !finite(next) {
			return s.r, ErrNonFinite
		}
		if next == x1 {
			return s.stagnate()
		}
		val, err := s.eval(next)
		if err != nil {
			return s.r, err
		}
		s.r.Iterations++
		s.set(next, val)
		if s.residual(val) {
			return s.done(Residual)
		}
		if math.Abs(next-x1) <= s.xtol(x1, next) {
			return s.stagnate()
		}
		x0, f0, x1, f1 = x1, f1, next, val
	}
	return s.limit()
}

// SafeguardedNewton interleaves Newton proposals with bisection, retaining
// a verified sign-changing bracket even when the derivative is zero.
func SafeguardedNewton(ctx context.Context, f, df Function, a, b float64, o Options) (Result, error) {
	s, err := configure(ctx, f, o, false)
	if err != nil {
		return Result{}, err
	}
	if df == nil {
		return s.r, ErrInvalidOptions
	}
	fa, fb, err := s.startBracket(a, b)
	if err != nil {
		return s.r, err
	}
	if s.residual(s.r.Value) {
		return s.done(Residual)
	}
	forceBisect := false
	for s.r.Iterations < s.o.MaxIterations {
		if s.interval(a, b) {
			return s.done(Interval)
		}
		x, fx := s.r.Root, s.r.Value
		next := midpoint(a, b)
		if !forceBisect {
			slope, err := s.derivative(df, x)
			if err != nil {
				return s.r, err
			}
			if slope != 0 {
				proposal := x - fx/slope
				if inside(proposal, a, b) && math.Abs(proposal-x) <= .75*math.Abs(b-a) {
					next = proposal
				}
			}
		}
		// If a Newton proposal barely shrank the bracket, force the next
		// iteration to bisect. This retains progress even for poor derivatives.
		oldWidth := math.Abs(b/2 - a/2)
		if next == x {
			next = midpoint(a, b)
		}
		val, err := s.eval(next)
		if err != nil {
			return s.r, err
		}
		s.r.Iterations++
		if s.residual(val) {
			s.set(next, val)
			if val == 0 {
				s.bracket(next, val, next, val)
			}
			return s.done(Residual)
		}
		if signDiff(fa, val) {
			b, fb = next, val
		} else {
			a, fa = next, val
		}
		s.bracket(a, fa, b, fb)
		forceBisect = math.Abs(b/2-a/2) > .75*oldWidth
	}
	if s.interval(a, b) {
		return s.done(Interval)
	}
	return s.limit()
}
