package integration

import (
	"context"
	"math"
)

type Method uint8

const (
	Midpoint Method = iota
	Trapezoid
	Simpson
)

// Composite evaluates a fixed uniform quadrature rule. Simpson requires an
// even number of subintervals. Converged means the rule completed; fixed
// rules do not provide an estimated error.
func Composite(ctx context.Context, f Function, a, b float64, n int, method Method) (r Result, err error) {
	if err = validate(ctx, f, a, b); err != nil {
		return
	}
	if n < 1 || n == math.MaxInt || method > Simpson || method == Simpson && n%2 != 0 {
		return r, ErrInvalidOptions
	}
	if a == b {
		r.Converged = true
		return
	}
	h := (b - a) / float64(n)
	if h == 0 || a+h == a {
		return r, ErrRoundoff
	}
	e := evaluator{ctx: ctx, f: f}
	defer func() { r.Evaluations = e.count }()
	var sum compensated
	if method == Midpoint {
		for i := 0; i < n; i++ {
			x := a + (float64(i)+.5)*h
			v, err := e.at(x)
			if err != nil {
				return r, err
			}
			sum.add(h * v)
		}
	} else {
		for i := 0; i <= n; i++ {
			x := a + float64(i)*h
			if i == n {
				x = b
			}
			v, err := e.at(x)
			if err != nil {
				return r, err
			}
			w := h
			if method == Trapezoid {
				if i == 0 || i == n {
					w *= .5
				}
			} else {
				w /= 3
				if i != 0 && i != n {
					if i%2 == 0 {
						w *= 2
					} else {
						w *= 4
					}
				}
			}
			sum.add(w * v)
		}
	}
	r.Value = sum.value()
	r.Intervals = n
	if !finite(r.Value) {
		return r, ErrNonFinite
	}
	r.Converged = true
	return
}

// GaussLegendre constructs n Legendre nodes/weights and integrates a smooth
// function with n interior evaluations. Exactly integrates polynomials of
// degree <= 2*n-1 in exact arithmetic. n is bounded to 1024.
func GaussLegendre(ctx context.Context, f Function, a, b float64, n int) (r Result, err error) {
	if err = validate(ctx, f, a, b); err != nil {
		return
	}
	if n < 1 || n > 1024 {
		return r, ErrInvalidOptions
	}
	if a == b {
		r.Converged = true
		return
	}
	e := evaluator{ctx: ctx, f: f}
	defer func() { r.Evaluations = e.count }()
	center, half := mid(a, b), (b-a)*.5
	if half == 0 || center == a || center == b {
		return r, ErrRoundoff
	}
	var sum compensated
	legendre := func(x float64) (float64, float64) {
		p, prev := x, 1.
		for k := 2; k <= n; k++ {
			prev, p = p, ((2*float64(k)-1)*x*p-(float64(k)-1)*prev)/float64(k)
		}
		return p, float64(n) * (prev - x*p) / (1 - x*x)
	}
	for i := 0; i < (n+1)/2; i++ {
		if err := ctx.Err(); err != nil {
			return r, err
		}
		x := math.Cos(math.Pi * (float64(i) + .75) / (float64(n) + .5))
		ok := false
		for k := 0; k < 64; k++ {
			p, d := legendre(x)
			next := x - p/d
			if !finite(next) {
				return r, ErrNonFinite
			}
			if math.Abs(next-x) <= 4*(math.Nextafter(1, 2)-1) {
				x = next
				ok = true
				break
			}
			x = next
		}
		if !ok {
			return r, ErrRoundoff
		}
		if n%2 == 1 && i == n/2 {
			x = 0
		}
		_, d := legendre(x)
		w := 2 / ((1 - x*x) * d * d)
		u, err := e.at(center - half*x)
		if err != nil {
			return r, err
		}
		sum.add((half * w) * u)
		if x != 0 {
			v, err := e.at(center + half*x)
			if err != nil {
				return r, err
			}
			sum.add((half * w) * v)
		}
	}
	r.Value = sum.value()
	r.Intervals = 1
	if !finite(r.Value) {
		return r, ErrNonFinite
	}
	r.Converged = true
	return
}

// Romberg extrapolates nested trapezoidal rules; it is intended for smooth
// finite-interval integrands. Breakpoints are handled by adaptive methods.
func Romberg(ctx context.Context, f Function, a, b float64, o Options) (r Result, err error) {
	if err = validate(ctx, f, a, b); err != nil {
		return
	}
	if err = defaults(&o); err != nil {
		return
	}
	if len(o.Breakpoints) > 0 {
		return r, ErrInvalidOptions
	}
	r.Estimated = true
	if a == b {
		r.Converged = true
		return
	}
	e := evaluator{ctx: ctx, f: f, limit: o.MaxEvaluations}
	defer func() { r.Evaluations = e.count }()
	fa, err := e.at(a)
	if err != nil {
		return r, err
	}
	fb, err := e.at(b)
	if err != nil {
		return r, err
	}
	half := (b - a) * .5
	prev := []float64{half*fa + half*fb}
	r.Value = prev[0]
	r.AbsError = math.Inf(1)
	r.Intervals = 1
	if !finite(r.Value) {
		return r, ErrNonFinite
	}
	n := 1
	for k := 1; k < 31; k++ {
		if n > o.MaxIntervals/2 {
			return r, ErrIntervalLimit
		}
		n *= 2
		h := (b - a) / float64(n)
		if h == 0 || a+h == a {
			return r, ErrRoundoff
		}
		var sum compensated
		for i := 1; i < n; i += 2 {
			v, er := e.at(a + float64(i)*h)
			if er != nil {
				return r, er
			}
			sum.add(h * v)
		}
		row := make([]float64, k+1)
		row[0] = prev[0]*.5 + sum.value()
		power := 4.
		for j := 1; j <= k; j++ {
			row[j] = row[j-1] + (row[j-1]-prev[j-1])/(power-1)
			power *= 4
		}
		r.Value = row[k]
		r.AbsError = math.Abs(row[k] - prev[k-1])
		r.Intervals = n
		if !finite(r.Value) || !finite(r.AbsError) {
			return r, ErrNonFinite
		}
		if r.AbsError <= max(o.AbsoluteTolerance, o.RelativeTolerance*math.Abs(r.Value)) {
			r.Converged = true
			return
		}
		prev = row
	}
	return r, ErrRoundoff
}
