package polynomial

import (
	"context"
	"math"
	"math/cmplx"
	"sort"

	"go-toolkit/algo/numeric/internal/num"
)

type RootOptions struct {
	// Tolerance bounds the coefficientwise normalized backward residual.
	Tolerance     float64
	MaxIterations int
	MaxDegree     int
}
type RootResult struct {
	Roots            []complex128
	MaxBackwardError float64
	Iterations       int
	Converged        bool
}

func asComplex[T Scalar](v T) complex128 { return complex(num.Real(v), num.Imag(v)) }
func logAbs(z complex128) float64 {
	a, b := math.Abs(real(z)), math.Abs(imag(z))
	s := max(a, b)
	if s == 0 {
		return math.Inf(-1)
	}
	t := min(a, b) / s
	return math.Log(s) + .5*math.Log1p(t*t)
}
func phase(z complex128) complex128 {
	s := max(math.Abs(real(z)), math.Abs(imag(z)))
	z = complex(real(z)/s, imag(z)/s)
	return z / complex(cmplx.Abs(z), 0)
}
func eval(c []complex128, z complex128) (v, d complex128, backward float64) {
	var denom float64
	a := cmplx.Abs(z)
	for i := len(c) - 1; i >= 0; i-- {
		d = d*z + v
		v = v*z + c[i]
		denom = denom*a + cmplx.Abs(c[i])
	}
	if denom == 0 {
		if v == 0 {
			return v, d, 0
		}
		return v, d, math.Inf(1)
	}
	if !num.Finite(v) || !num.Finite(d) || !num.FiniteReal(denom) {
		return v, d, math.Inf(1)
	}
	return v, d, cmplx.Abs(v) / denom
}

// Roots computes all complex roots. Exact leading/trailing zeros are
// handled structurally. Degree one and two use closed forms; other degrees
// use simultaneous Aberth-Ehrlich iteration on a variable-scaled monic
// polynomial. Convergence is a backward-residual criterion, not a forward
// accuracy or multiplicity certificate; clustered roots are ill-conditioned.
func (p Polynomial[T]) Roots(ctx context.Context, o RootOptions) (out RootResult, err error) {
	if ctx == nil || o.Tolerance < 0 || !num.FiniteReal(o.Tolerance) || o.MaxDegree < 0 || o.MaxIterations < 0 {
		return out, ErrInvalidOptions
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-12
	}
	if o.MaxDegree == 0 {
		o.MaxDegree = 256
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 2000
	}
	if err = ctx.Err(); err != nil {
		return
	}
	if p.IsZero() {
		return out, ErrIndeterminate
	}
	if p.Degree() > o.MaxDegree {
		return out, ErrDimension
	}
	start := 0
	for start < len(p.c)-1 && p.c[start] == 0 {
		start++
	}
	c := make([]complex128, len(p.c)-start)
	for i, v := range p.c[start:] {
		c[i] = asComplex(v)
	}
	n := len(c) - 1
	out.Roots = make([]complex128, start)
	if n == 0 {
		out.Converged = true
		return
	}
	lead := c[n]
	lp := logAbs(lead)
	// Scale x = scale*z so all monic coefficients in z have magnitude <= 1.
	scaleLog := math.Inf(-1)
	for i := 0; i < n; i++ {
		if c[i] == 0 {
			continue
		}
		scaleLog = max(scaleLog, (logAbs(c[i])-lp)/float64(n-i))
	}
	scale := math.Exp(scaleLog)
	if scale == 0 || !num.FiniteReal(scale) {
		return out, ErrNonFinite
	}
	if n == 1 {
		// Closed-form linear roots avoid the extra rounding of log scaling.
		z := -c[0] / c[1]
		if !num.Finite(z) || z == 0 {
			return out, ErrNonFinite
		}
		out.Roots = append(out.Roots, z)
		sort.Slice(out.Roots, func(i, j int) bool {
			a, b := out.Roots[i], out.Roots[j]
			return real(a) < real(b) || real(a) == real(b) && imag(a) < imag(b)
		})
		out.Converged = true
		// Compute normalized residual in scaled coordinates without overflow.
		normalized := phase(c[0]) * cmplx.Conj(phase(c[1])) * complex(math.Exp(logAbs(c[0])-lp-scaleLog), 0)
		_, _, out.MaxBackwardError = eval([]complex128{normalized, 1}, complex(real(z)/scale, imag(z)/scale))
		out.Converged = out.MaxBackwardError <= o.Tolerance
		if !out.Converged {
			return out, ErrNoConvergence
		}
		return
	}
	normalized := make([]complex128, n+1)
	normalized[n] = 1
	leadPhase := cmplx.Conj(phase(lead))
	for i := 0; i < n; i++ {
		if c[i] == 0 {
			continue
		}
		amp := math.Exp(min(0, logAbs(c[i])-lp-float64(n-i)*scaleLog))
		if amp == 0 {
			return out, ErrNonFinite
		}
		normalized[i] = phase(c[i]) * leadPhase * complex(amp, 0)
	}
	z := make([]complex128, n)
	publish := func() error {
		out.Roots = out.Roots[:start]
		out.MaxBackwardError = 0
		for _, v := range z {
			x := complex(real(v)*scale, imag(v)*scale)
			if !num.Finite(x) || x == 0 {
				return ErrNonFinite
			}
			out.Roots = append(out.Roots, x)
			u := complex(real(x)/scale, imag(x)/scale)
			_, _, be := eval(normalized, u)
			out.MaxBackwardError = max(out.MaxBackwardError, be)
		}
		sort.Slice(out.Roots, func(i, j int) bool {
			a, b := out.Roots[i], out.Roots[j]
			return real(a) < real(b) || real(a) == real(b) && imag(a) < imag(b)
		})
		return nil
	}
	if n == 2 {
		b, c := normalized[1], normalized[0]
		disc := cmplx.Sqrt(b*b - 4*c)
		if cmplx.Abs(b-disc) > cmplx.Abs(b+disc) {
			disc = -disc
		}
		q := -.5 * (b + disc)
		if q == 0 {
			return out, ErrNonFinite
		}
		z[0], z[1] = q, c/q
		if err = publish(); err != nil {
			return
		}
		out.Converged = out.MaxBackwardError <= o.Tolerance
		if !out.Converged {
			return out, ErrNoConvergence
		}
		return
	}
	for i := range z {
		angle := 2 * math.Pi * (float64(i) + .375) / float64(n)
		z[i] = cmplx.Rect(1.5, angle)
	}
	next := make([]complex128, n)
	converged := false
	for k := 0; k < o.MaxIterations; k++ {
		if err = ctx.Err(); err != nil {
			return
		}
		maxstep := 0.
		for i, v := range z {
			if i%16 == 0 {
				if err = ctx.Err(); err != nil {
					return
				}
			}
			f, d, _ := eval(normalized, v)
			if !num.Finite(f) || !num.Finite(d) {
				return out, ErrNonFinite
			}
			if f == 0 {
				next[i] = v
				continue
			}
			var sum complex128
			coincident := false
			for j, w := range z {
				if j == i {
					continue
				}
				if v == w {
					coincident = true
					break
				}
				sum += 1 / (v - w)
			}
			var corr complex128
			if d == 0 || coincident {
				corr = cmplx.Rect(1e-6*max(1, cmplx.Abs(v)), float64(i+k+1))
			} else {
				// Algebraically f/(d-f*sum); use the Newton correction form
				// when the ratio is representable.
				w := f / d
				denom := 1 - w*sum
				if denom == 0 || !num.Finite(denom) || !num.Finite(w) {
					corr = f / (d - f*sum)
				} else {
					corr = w / denom
				}
			}
			if !num.Finite(corr) {
				return out, ErrNonFinite
			}
			mag := cmplx.Abs(corr)
			bound := max(1, cmplx.Abs(v))
			if mag > bound {
				corr *= complex(bound/mag, 0)
				mag = bound
			}
			next[i] = v - corr
			maxstep = max(maxstep, mag/bound)
		}
		z, next = next, z
		out.Iterations = k + 1
		if maxstep <= math.Sqrt(o.Tolerance) {
			be := 0.
			for _, v := range z {
				_, _, r := eval(normalized, v)
				be = max(be, r)
			}
			if be <= o.Tolerance {
				converged = true
				break
			}
		}
	}
	if err = publish(); err != nil {
		return
	}
	out.Converged = converged && out.MaxBackwardError <= o.Tolerance
	if !out.Converged {
		return out, ErrNoConvergence
	}
	return
}
