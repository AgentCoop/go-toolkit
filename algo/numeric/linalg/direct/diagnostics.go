package direct

import (
	"context"
	"math"
	"slices"

	"go-toolkit/ds/matrix/sparse/csc"
)

// matrixVisit streams the original matrix without converting CSC to dense.
type matrixVisit[T Scalar] func(func(i, j int, v T)) error

func denseVisit[T Scalar](ctx context.Context, n int, a []T) (matrixVisit[T], error) {
	if ctx == nil || n < 1 || n > math.MaxInt/n || len(a) != n*n {
		return nil, ErrDimension
	}
	return func(fn func(i, j int, v T)) error {
		for i := 0; i < n; i++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			for j := 0; j < n; j++ {
				fn(i, j, a[i*n+j])
			}
		}
		return ctx.Err()
	}, nil
}
func sparseVisit[T Scalar](ctx context.Context, p *csc.Pattern, v []T) (matrixVisit[T], error) {
	if ctx == nil || p == nil || p.Rows() < 1 || p.Rows() != p.Cols() || len(v) != p.NNZ() {
		return nil, ErrDimension
	}
	cp, ri := p.ColumnPointers(), p.RowIndices()
	return func(fn func(i, j int, v T)) error {
		for j := 0; j < p.Cols(); j++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			for k := cp[j]; k < cp[j+1]; k++ {
				fn(ri[k], j, v[k])
			}
		}
		return ctx.Err()
	}, nil
}

type ConditionOptions struct {
	// MaxIterations bounds the number of estimator steps (default 8).
	MaxIterations int
	// Exact computes the inverse 1-norm by solving every basis vector.
	// This is expensive and intended for small systems/reference tests.
	Exact bool
}

type ConditionEstimate struct {
	MatrixNorm, InverseNorm float64
	Condition, Reciprocal   float64
	Solves                  int
}

// EstimateDenseCondition estimates kappa_1(A) using a reusable factor of A.
func EstimateDenseCondition[T Scalar](ctx context.Context, n int, a []T, f Factor[T], o ConditionOptions) (ConditionEstimate, error) {
	each, err := denseVisit(ctx, n, a)
	if err != nil {
		return ConditionEstimate{}, err
	}
	return estimateCondition(ctx, n, each, f, o)
}

// EstimateSparseCondition estimates kappa_1(A) from original CSC values.
func EstimateSparseCondition[T Scalar](ctx context.Context, p *csc.Pattern, v []T, f Factor[T], o ConditionOptions) (ConditionEstimate, error) {
	each, err := sparseVisit(ctx, p, v)
	if err != nil {
		return ConditionEstimate{}, err
	}
	return estimateCondition(ctx, p.Rows(), each, f, o)
}
func fromReal[T Scalar](x float64) T {
	var v T
	switch any(v).(type) {
	case float64:
		return any(x).(T)
	case complex128:
		return any(complex(x, 0)).(T)
	}
	panic("unreachable")
}
func phase[T Scalar](v T) T {
	a := scalarAbs(v)
	if a == 0 {
		return fromReal[T](1)
	}
	switch x := any(v).(type) {
	case float64:
		return any(math.Copysign(1, x)).(T)
	case complex128:
		return any(complex(real(x)/a, imag(x)/a)).(T)
	}
	panic("unreachable")
}
func norm1[T Scalar](x []T) float64 {
	var s compensated
	for _, v := range x {
		s.add(scalarAbs(v))
	}
	return s.value()
}
func estimateCondition[T Scalar](ctx context.Context, n int, each matrixVisit[T], f Factor[T], o ConditionOptions) (ConditionEstimate, error) {
	var result ConditionEstimate
	if f == nil || f.Dimension() != n || o.MaxIterations < 0 {
		return result, ErrDimension
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 8
	}
	sums := make([]compensated, n)
	if err := each(func(_, j int, v T) { sums[j].add(scalarAbs(v)) }); err != nil {
		return result, err
	}
	for _, s := range sums {
		v := s.value()
		if !finite(v) {
			return result, ErrNonFinite
		}
		result.MatrixNorm = max(result.MatrixNorm, v)
	}
	if result.MatrixNorm == 0 {
		return result, ErrSingular
	}
	solve := func(b []T, adjoint bool) ([]T, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		var y []T
		var err error
		if adjoint {
			y, err = f.SolveConjTranspose(ctx, b)
		} else {
			y, err = f.Solve(ctx, b)
		}
		result.Solves++
		if err != nil {
			return nil, err
		}
		if len(y) != n {
			return nil, ErrDimension
		}
		return checkResult(y)
	}
	x := make([]T, n)
	if o.Exact {
		for j := 0; j < n; j++ {
			clear(x)
			x[j] = fromReal[T](1)
			y, err := solve(x, false)
			if err != nil {
				return result, err
			}
			norm := norm1(y)
			if !finite(norm) {
				return result, ErrNonFinite
			}
			result.InverseNorm = max(result.InverseNorm, norm)
		}
	} else {
		// Hager-style 1-norm estimation: apply A^-1 to a normalized probe,
		// then choose the basis coordinate maximizing the adjoint gradient.
		for i := range x {
			x[i] = fromReal[T](1 / float64(n))
		}
		last := -1
		for k := 0; k < o.MaxIterations; k++ {
			y, err := solve(x, false)
			if err != nil {
				return result, err
			}
			norm := norm1(y)
			if !finite(norm) {
				return result, ErrNonFinite
			}
			if k > 0 && norm <= result.InverseNorm {
				break
			}
			result.InverseNorm = norm
			for i, v := range y {
				x[i] = phase(v)
			}
			z, err := solve(x, true)
			if err != nil {
				return result, err
			}
			j := 0
			for i := 1; i < n; i++ {
				if scalarAbs(z[i]) > scalarAbs(z[j]) {
					j = i
				}
			}
			g := scalarAbs(z[j])
			if !finite(g) {
				return result, ErrNonFinite
			}
			if j == last || g <= norm {
				break
			}
			last = j
			clear(x)
			x[j] = fromReal[T](1)
		}
		// An alternating, increasing probe guards against a common cycling/
		// cancellation case. Normalize before applying the inverse.
		if n > 1 {
			for i := range x {
				v := (1 + float64(i)/float64(n-1)) / (1.5 * float64(n))
				if i%2 != 0 {
					v = -v
				}
				x[i] = fromReal[T](v)
			}
			y, err := solve(x, false)
			if err != nil {
				return result, err
			}
			norm := norm1(y)
			if !finite(norm) {
				return result, ErrNonFinite
			}
			result.InverseNorm = max(result.InverseNorm, norm)
		}
	}
	if result.InverseNorm <= 0 {
		return result, ErrSingular
	}
	// Form both products using exponents to preserve tiny reciprocals.
	m, e := math.Frexp(result.MatrixNorm)
	r, k := math.Frexp(result.InverseNorm)
	result.Condition = max(1, math.Ldexp(m*r, e+k))
	result.Reciprocal = min(1, math.Ldexp(1/(m*r), -e-k))
	return result, nil
}

// compensated is Neumaier summation. The residual also accumulates the
// rounding error of each multiplication using FMA.
type compensated struct{ sum, correction float64 }

func (s *compensated) add(x float64) {
	t := s.sum + x
	if math.Abs(s.sum) >= math.Abs(x) {
		s.correction += (s.sum - t) + x
	} else {
		s.correction += (x - t) + s.sum
	}
	s.sum = t
}
func (s compensated) value() float64 { return s.sum + s.correction }
func (s *compensated) product(a, b float64) {
	p := a * b
	s.add(p)
	s.add(math.FMA(a, b, -p))
}

type residualSum struct{ re, im compensated }

func parts[T Scalar](v T) (float64, float64) {
	switch x := any(v).(type) {
	case float64:
		return x, 0
	case complex128:
		return real(x), imag(x)
	}
	panic("unreachable")
}
func residualValue[T Scalar](s residualSum) T {
	var v T
	switch any(v).(type) {
	case float64:
		return any(s.re.value()).(T)
	case complex128:
		return any(complex(s.re.value(), s.im.value())).(T)
	}
	panic("unreachable")
}

// RefinementOptions controls iterative correction using a factor of the
// original system (possibly wrapped around its scaled/permuted form).
type RefinementOptions struct {
	// MaxIterations is the maximum number of correction solves (default 5).
	MaxIterations int
	// Tolerance is the componentwise relative backward error target
	// (default 8 times float64 machine epsilon).
	Tolerance float64
}

type RefinementResult[T Scalar] struct {
	X                    []T
	Iterations           int
	ResidualNorm         float64
	BackwardError        float64
	Converged, Stagnated bool
}

// RefineDense uses compensated original-system residuals. A nil initial
// solution starts with a factor solve. Reaching the limit or stagnating
// returns the best solution with Converged=false, not a successful claim.
func RefineDense[T Scalar](ctx context.Context, n int, a, b []T, f Factor[T], initial []T, o RefinementOptions) (RefinementResult[T], error) {
	each, err := denseVisit(ctx, n, a)
	if err != nil {
		return RefinementResult[T]{}, err
	}
	return refine(ctx, n, each, b, f, initial, o)
}
func RefineSparse[T Scalar](ctx context.Context, p *csc.Pattern, v, b []T, f Factor[T], initial []T, o RefinementOptions) (RefinementResult[T], error) {
	each, err := sparseVisit(ctx, p, v)
	if err != nil {
		return RefinementResult[T]{}, err
	}
	return refine(ctx, p.Rows(), each, b, f, initial, o)
}
func refine[T Scalar](ctx context.Context, n int, each matrixVisit[T], b []T, f Factor[T], initial []T, o RefinementOptions) (RefinementResult[T], error) {
	var result RefinementResult[T]
	if f == nil || f.Dimension() != n || o.MaxIterations < 0 || o.Tolerance < 0 || !finite(o.Tolerance) {
		return result, ErrDimension
	}
	if err := validateRHS(ctx, n, b); err != nil {
		return result, err
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 5
	}
	if o.Tolerance == 0 {
		o.Tolerance = 8 * (math.Nextafter(1, 2) - 1)
	}
	x := slices.Clone(initial)
	if initial == nil {
		var err error
		x, err = f.Solve(ctx, b)
		if err != nil {
			return result, err
		}
	}
	if err := validateRHS(ctx, n, x); err != nil {
		return result, err
	}
	sums := make([]residualSum, n)
	// Scale the nonnegative denominator sums by their largest term, avoiding
	// overflowing a sum of otherwise finite terms.
	denom := make([]positiveSum, n)
	residual := make([]T, n)
	computeResidual := func(x []T) (float64, float64, error) {
		clear(sums)
		clear(denom)
		for i, v := range b {
			re, im := parts(v)
			sums[i].re.add(re)
			sums[i].im.add(im)
			denom[i].add(scalarAbs(v), 1)
		}
		if err := each(func(i, j int, v T) {
			ar, ai := parts(v)
			xr, xi := parts(x[j])
			sums[i].re.product(-ar, xr)
			sums[i].re.product(ai, xi)
			sums[i].im.product(-ar, xi)
			sums[i].im.product(-ai, xr)
			denom[i].add(scalarAbs(v), scalarAbs(x[j]))
		}); err != nil {
			return 0, 0, err
		}
		var rn, be float64
		for i, s := range sums {
			residual[i] = residualValue[T](s)
			r := scalarAbs(residual[i])
			if !finite(r) || !denom[i].valid() {
				return 0, 0, ErrNonFinite
			}
			rn = max(rn, r)
			ratio := denom[i].ratio(r)
			if !finite(ratio) {
				return 0, 0, ErrNonFinite
			}
			be = max(be, ratio)
		}
		return rn, be, nil
	}
	rn, be, err := computeResidual(x)
	if err != nil {
		return result, err
	}
	result.X = x
	result.ResidualNorm = rn
	result.BackwardError = be
	for result.Iterations < o.MaxIterations && result.BackwardError > o.Tolerance {
		if err := ctx.Err(); err != nil {
			return result, err
		}
		d, err := f.Solve(ctx, residual)
		if err != nil {
			return result, err
		}
		if err := validateRHS(ctx, n, d); err != nil {
			return result, err
		}
		candidate := make([]T, n)
		changed := false
		for i, v := range x {
			candidate[i] = v + d[i]
			if candidate[i] != v {
				changed = true
			}
			if !scalarFinite(candidate[i]) {
				return result, ErrNonFinite
			}
		}
		result.Iterations++
		if !changed {
			result.Stagnated = true
			break
		}
		rn, be, err := computeResidual(candidate)
		if err != nil {
			return result, err
		}
		if be >= result.BackwardError {
			result.Stagnated = true
			break
		}
		x = candidate
		result.X = x
		result.ResidualNorm = rn
		result.BackwardError = be
	}
	result.Converged = result.BackwardError <= o.Tolerance
	return result, nil
}

// positiveSum stores nonnegative sums in normalized exponent form.
type positiveSum struct {
	m float64
	e int
}

func (s *positiveSum) add(a, b float64) {
	if !finite(a) || !finite(b) {
		s.m = math.NaN()
		return
	}
	if a == 0 || b == 0 {
		return
	}
	am, ae := math.Frexp(a)
	bm, be := math.Frexp(b)
	m, e := math.Frexp(am * bm)
	e += ae + be
	if s.m == 0 {
		s.m, s.e = m, e
		return
	}
	if e > s.e {
		s.m = math.Ldexp(s.m, s.e-e) + m
		s.e = e
	} else {
		s.m += math.Ldexp(m, e-s.e)
	}
	s.m, e = math.Frexp(s.m)
	s.e += e
}
func (s positiveSum) valid() bool { return finite(s.m) }
func (s positiveSum) ratio(a float64) float64 {
	if a == 0 {
		return 0
	}
	if s.m == 0 {
		return math.Inf(1)
	}
	m, e := math.Frexp(a)
	return math.Ldexp(m/s.m, e-s.e)
}
