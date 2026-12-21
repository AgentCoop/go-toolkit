// Package iterative implements reusable matrix-free Krylov methods on host
// float64 and complex128 vectors. Operators and preconditioners are supplied
// independently of matrix storage and may be reused across solves.
package iterative

import (
	"context"
	"errors"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/operator"
	"math"
	"slices"
)

type Scalar interface{ float64 | complex128 }
type Method uint8

const (
	MethodCG Method = iota
	MethodGMRES
	MethodBiCGSTAB
	MethodMINRES
)

func (m Method) String() string {
	switch m {
	case MethodCG:
		return "cg"
	case MethodGMRES:
		return "gmres"
	case MethodBiCGSTAB:
		return "bicgstab"
	case MethodMINRES:
		return "minres"
	}
	return "unknown"
}

var (
	ErrDimension           = operator.ErrDimension
	ErrNonFinite           = operator.ErrNonFinite
	ErrInvalidOptions      = errors.New("iterative: invalid options")
	ErrBreakdown           = errors.New("iterative: Krylov recurrence breakdown")
	ErrNotPositiveDefinite = errors.New("iterative: nonpositive curvature or preconditioner")
	ErrNotHermitian        = errors.New("iterative: non-Hermitian inner product")
	ErrBasisLimit          = errors.New("iterative: GMRES basis storage limit exceeded")
	ErrNoConvergence       = errors.New("iterative: iteration limit reached")
)

type StopReason string

const (
	StopConverged      StopReason = "converged"
	StopIterationLimit StopReason = "iteration_limit"
	StopBreakdown      StopReason = "breakdown"
	StopFailure        StopReason = "failure"
)

// Options configures stopping in the ORIGINAL system norm:
// ||b-A*x||_2 <= max(AbsoluteTolerance, RelativeTolerance*||b||_2).
// If both tolerances are zero, RelativeTolerance defaults to 1e-8.
// The preconditioner applies M^-1, not M. CG and MINRES require it to be
// Hermitian positive definite and fixed during the solve.
type Options[T Scalar] struct {
	Method                               Method
	RelativeTolerance, AbsoluteTolerance float64
	MaxIterations                        int // default 1000
	Restart                              int // GMRES subspace dimension; default 30, capped by n/max iterations
	MaxBasisElements                     int // GMRES basis/QR scalar budget, default 10 million
	ResidualCheckInterval                int // CG/BiCGSTAB verified residual interval, default 25
	Initial                              []T // optional initial guess, copied
	Preconditioner                       operator.Operator[T]
}

// Stats contains device-independent convergence and work counters.
type Stats struct {
	Converged                                           bool
	Reason                                              StopReason
	Iterations, Restarts                                int
	MatrixProducts, PreconditionerApplications          int
	InitialResidualNorm, ResidualNorm, RelativeResidual float64
}

// Result contains an owned host solution and convergence statistics.
type Result[T Scalar] struct {
	X []T
	Stats
}

// Solve dispatches the requested method. Iteration-limit exhaustion returns
// ErrNoConvergence and the last iterate. Numerical breakdown returns its
// sentinel error. Successful convergence is always confirmed using a fresh
// unpreconditioned residual, never solely a recurrence estimate.
func Solve[T Scalar](ctx context.Context, a operator.Operator[T], b []T, o Options[T]) (Result[T], error) {
	var empty Result[T]
	if ctx == nil || a == nil || a.Dimension() < 1 || len(b) != a.Dimension() {
		return empty, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return empty, err
	}
	if err := defaults(&o); err != nil {
		return empty, err
	}
	n := a.Dimension()
	if o.Initial != nil && len(o.Initial) != n || o.Preconditioner != nil && o.Preconditioner.Dimension() != n {
		return empty, ErrDimension
	}
	if !num.AllFinite(b) || !num.AllFinite(o.Initial) {
		return empty, ErrNonFinite
	}
	if o.Method == MethodGMRES {
		o.Restart = min(o.Restart, n, o.MaxIterations)
		// V, Z and H dominate storage. Include scalar Givens/workspace arrays.
		m, cap := o.Restart, o.MaxBasisElements
		if m > cap/4 || n > (cap/(2*m+1)) {
			return empty, ErrBasisLimit
		}
		remaining := cap - n*(2*m+1)
		if m > remaining/(m+1) {
			return empty, ErrBasisLimit
		}
		remaining -= m * (m + 1)
		if m > remaining/4 || remaining-4*m < 1 {
			return empty, ErrBasisLimit
		}
	}
	s := &solver[T]{ctx: ctx, a: a, b: b, o: o, n: n,
		r: make([]T, n), truth: make([]T, n), ax: make([]T, n)}
	s.result.X = make([]T, n)
	copy(s.result.X, o.Initial)
	s.bnorm = num.Norm(b)
	if !num.FiniteReal(s.bnorm) {
		return empty, ErrNonFinite
	}
	s.tol = max(o.AbsoluteTolerance, o.RelativeTolerance*s.bnorm)
	if !num.FiniteReal(s.tol) {
		return empty, ErrInvalidOptions
	}
	if o.Initial == nil {
		copy(s.r, b)
		s.record(s.bnorm)
	} else if err := s.residual(s.r); err != nil {
		return s.fail(err)
	}
	s.result.InitialResidualNorm = s.result.ResidualNorm
	if s.result.ResidualNorm <= s.tol {
		return s.success()
	}
	switch o.Method {
	case MethodCG:
		return s.cg()
	case MethodGMRES:
		return s.gmres()
	case MethodBiCGSTAB:
		return s.bicgstab()
	case MethodMINRES:
		return s.minres()
	}
	return empty, ErrInvalidOptions
}

// CG solves Hermitian positive-definite systems (preconditioned if provided).
func CG[T Scalar](ctx context.Context, a operator.Operator[T], b []T, o Options[T]) (Result[T], error) {
	o.Method = MethodCG
	return Solve(ctx, a, b, o)
}

// PCG is CG with an explicitly required preconditioner.
func PCG[T Scalar](ctx context.Context, a operator.Operator[T], b []T, o Options[T]) (Result[T], error) {
	if o.Preconditioner == nil {
		return Result[T]{}, ErrInvalidOptions
	}
	return CG(ctx, a, b, o)
}
func GMRES[T Scalar](ctx context.Context, a operator.Operator[T], b []T, o Options[T]) (Result[T], error) {
	o.Method = MethodGMRES
	return Solve(ctx, a, b, o)
}
func BiCGSTAB[T Scalar](ctx context.Context, a operator.Operator[T], b []T, o Options[T]) (Result[T], error) {
	o.Method = MethodBiCGSTAB
	return Solve(ctx, a, b, o)
}
func MINRES[T Scalar](ctx context.Context, a operator.Operator[T], b []T, o Options[T]) (Result[T], error) {
	o.Method = MethodMINRES
	return Solve(ctx, a, b, o)
}

func defaults[T Scalar](o *Options[T]) error {
	if o.Method > MethodMINRES || o.MaxIterations < 0 || o.Restart < 0 || o.MaxBasisElements < 0 || o.ResidualCheckInterval < 0 ||
		o.RelativeTolerance < 0 || o.AbsoluteTolerance < 0 || !num.FiniteReal(o.RelativeTolerance) || !num.FiniteReal(o.AbsoluteTolerance) {
		return ErrInvalidOptions
	}
	if o.RelativeTolerance == 0 && o.AbsoluteTolerance == 0 {
		o.RelativeTolerance = 1e-8
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 1000
	}
	if o.Restart == 0 {
		o.Restart = 30
	}
	if o.MaxBasisElements == 0 {
		o.MaxBasisElements = 10_000_000
	}
	if o.ResidualCheckInterval == 0 {
		o.ResidualCheckInterval = 25
	}
	return nil
}

type solver[T Scalar] struct {
	ctx          context.Context
	a            operator.Operator[T]
	b            []T
	o            Options[T]
	n            int
	r, truth, ax []T
	bnorm, tol   float64
	result       Result[T]
}

func (s *solver[T]) matvec(dst, src []T) error {
	if err := s.ctx.Err(); err != nil {
		return err
	}
	if !num.AllFinite(src) {
		return ErrNonFinite
	}
	s.result.MatrixProducts++
	if err := s.a.Apply(s.ctx, dst, src); err != nil {
		return err
	}
	return operator.Check(s.ctx, dst)
}
func (s *solver[T]) prec(dst, src []T) error {
	if err := s.ctx.Err(); err != nil {
		return err
	}
	if !num.AllFinite(src) {
		return ErrNonFinite
	}
	if s.o.Preconditioner == nil {
		copy(dst, src)
		return nil
	}
	s.result.PreconditionerApplications++
	if err := s.o.Preconditioner.Apply(s.ctx, dst, src); err != nil {
		return err
	}
	return operator.Check(s.ctx, dst)
}
func (s *solver[T]) record(norm float64) {
	s.result.ResidualNorm = norm
	s.result.RelativeResidual = norm
	if s.bnorm != 0 {
		s.result.RelativeResidual = norm / s.bnorm
	}
}
func (s *solver[T]) residual(dst []T) error {
	if err := s.matvec(s.ax, s.result.X); err != nil {
		return err
	}
	for i, v := range s.b {
		dst[i] = v - s.ax[i]
	}
	norm := num.Norm(dst)
	if !num.FiniteReal(norm) {
		return ErrNonFinite
	}
	s.record(norm)
	return nil
}
func (s *solver[T]) success() (Result[T], error) {
	s.result.Reason = StopConverged
	s.result.Converged = true
	return s.result, nil
}
func (s *solver[T]) fail(err error) (Result[T], error) {
	s.result.Reason = StopFailure
	return s.result, err
}
func (s *solver[T]) stop(err error) (Result[T], error) {
	if e := s.residual(s.truth); e != nil {
		return s.fail(e)
	}
	if s.result.ResidualNorm <= s.tol {
		return s.success()
	}
	if errors.Is(err, ErrNoConvergence) {
		s.result.Reason = StopIterationLimit
	} else {
		s.result.Reason = StopBreakdown
	}
	return s.result, err
}

// check confirms recurrence convergence and periodically measures the true
// residual. If a candidate recurrence falsely converged, restart with the
// true residual; no estimated residual is ever reported as verified.
func (s *solver[T]) check() (done, restart bool, err error) {
	norm := num.Norm(s.r)
	if !num.FiniteReal(norm) || !num.AllFinite(s.result.X) {
		return false, false, ErrNonFinite
	}
	apparent := norm <= s.tol
	if !apparent && s.result.Iterations%s.o.ResidualCheckInterval != 0 && s.result.Iterations < s.o.MaxIterations {
		return false, false, nil
	}
	if err = s.residual(s.truth); err != nil {
		return
	}
	if s.result.ResidualNorm <= s.tol {
		return true, false, nil
	}
	if apparent {
		copy(s.r, s.truth)
		s.result.Restarts++
		return false, true, nil
	}
	return false, false, nil
}
func positiveInner[T Scalar](x, y []T) (float64, error) {
	dot := num.Dot(x, y)
	if !num.Finite(dot) {
		return 0, ErrNonFinite
	}
	d, ok := num.HermitianReal(dot, x, y)
	if !ok {
		return 0, ErrNotHermitian
	}
	if d <= 0 {
		return 0, ErrNotPositiveDefinite
	}
	return d, nil
}
func addScaled[T Scalar](dst, src []T, a T) {
	for i, v := range src {
		dst[i] += a * v
	}
}
func scaleCopy[T Scalar](dst, src []T, a T) {
	for i, v := range src {
		dst[i] = a * v
	}
}
func clone[T Scalar](x []T) []T   { return slices.Clone(x) }
func realT[T Scalar](x float64) T { return num.FromReal[T](x) }
func divideReal[T Scalar](x T, d float64) T {
	// Avoid overflow in 1/d when dividing a tiny vector by a tiny norm.
	if c, ok := any(x).(complex128); ok {
		return any(complex(real(c)/d, imag(c)/d)).(T)
	}
	return any(num.Real(x) / d).(T)
}
func normalize[T Scalar](dst, src []T, norm float64) {
	for i, v := range src {
		dst[i] = divideReal(v, norm)
	}
}
func hypot(a, b float64) float64 { return math.Hypot(a, b) }
