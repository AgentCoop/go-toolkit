package iterative

import (
	"go-toolkit/algo/numeric/internal/num"
	"math"
)

// Preconditioned MINRES uses the Hermitian Lanczos recurrence and incremental
// real Givens rotations. Only a fixed number of n-vectors is stored; no
// full Arnoldi basis or normal equations are formed.
func (s *solver[T]) minres() (Result[T], error) {
	rPrev, rCur, q, z, v := make([]T, s.n), clone(s.r), make([]T, s.n), make([]T, s.n), make([]T, s.n)
	older, old, w := make([]T, s.n), make([]T, s.n), make([]T, s.n)
	if err := s.prec(z, rCur); err != nil {
		return s.fail(err)
	}
	rho, err := positiveInner(rCur, z)
	if err != nil {
		return s.stop(err)
	}
	beta := math.Sqrt(rho)
	oldBeta, dbar, eps, phiBar, cs, sn := 0., 0., 0., beta, -1., 0.
	for s.result.Iterations < s.o.MaxIterations {
		if beta == 0 {
			return s.stop(ErrBreakdown)
		}
		normalize(v, z, beta)
		if err := s.matvec(q, v); err != nil {
			return s.fail(err)
		}
		if s.result.Iterations > 0 {
			addScaled(q, rPrev, -realT[T](beta/oldBeta))
		}
		dot := num.Dot(v, q)
		if !num.Finite(dot) {
			return s.fail(ErrNonFinite)
		}
		alpha, ok := num.HermitianReal(dot, v, q)
		if !ok {
			return s.stop(ErrNotHermitian)
		}
		addScaled(q, rCur, -realT[T](alpha/beta))
		rPrev, rCur, q = rCur, q, rPrev
		if err := s.prec(z, rCur); err != nil {
			return s.fail(err)
		}
		oldBeta = beta
		if num.Norm(rCur) == 0 {
			beta = 0
		} else {
			rho, err = positiveInner(rCur, z)
			if err != nil {
				return s.stop(err)
			}
			beta = math.Sqrt(rho)
		}
		oldEps := eps
		delta := cs*dbar + sn*alpha
		gbar := sn*dbar - cs*alpha
		eps = sn * beta
		dbar = -cs * beta
		gamma := hypot(gbar, beta)
		if gamma == 0 {
			return s.stop(ErrBreakdown)
		}
		if !num.FiniteReal(gamma) {
			return s.fail(ErrNonFinite)
		}
		cs, sn = gbar/gamma, beta/gamma
		phi := cs * phiBar
		phiBar = sn * phiBar
		for i, vi := range v {
			w[i] = divideReal(vi-realT[T](oldEps)*older[i]-realT[T](delta)*old[i], gamma)
		}
		addScaled(s.result.X, w, realT[T](phi))
		older, old, w = old, w, older
		s.result.Iterations++
		// The Lanczos estimate is a preconditioned norm. Always verify in the
		// original coordinates, including when a preconditioner rescales A.
		if err := s.residual(s.truth); err != nil {
			return s.fail(err)
		}
		if s.result.ResidualNorm <= s.tol {
			return s.success()
		}
		if beta == 0 {
			return s.stop(ErrBreakdown)
		}
	}
	return s.stop(ErrNoConvergence)
}
