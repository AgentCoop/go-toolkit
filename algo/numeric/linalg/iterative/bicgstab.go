package iterative

import "go-toolkit/algo/numeric/internal/num"

// Right-preconditioned BiCGSTAB; matrix products always use A and the
// stopping test always uses the original (unpreconditioned) residual.
func (s *solver[T]) bicgstab() (Result[T], error) {
	shadow, p, v, y, t, z, mid := make([]T, s.n), make([]T, s.n), make([]T, s.n), make([]T, s.n), make([]T, s.n), make([]T, s.n), make([]T, s.n)
	var rhoOld, alpha, omega T
	restart := true
	for s.result.Iterations < s.o.MaxIterations {
		if restart {
			copy(shadow, s.r)
			copy(p, s.r)
		}
		rho := num.Dot(shadow, s.r)
		if !num.Finite(rho) {
			return s.fail(ErrNonFinite)
		}
		if rho == 0 {
			return s.stop(ErrBreakdown)
		}
		if !restart {
			if rhoOld == 0 || omega == 0 {
				return s.stop(ErrBreakdown)
			}
			beta := (rho / rhoOld) * (alpha / omega)
			if !num.Finite(beta) {
				return s.fail(ErrNonFinite)
			}
			for i, r := range s.r {
				p[i] = r + beta*(p[i]-omega*v[i])
			}
		}
		restart = false
		if err := s.prec(y, p); err != nil {
			return s.fail(err)
		}
		if err := s.matvec(v, y); err != nil {
			return s.fail(err)
		}
		denom := num.Dot(shadow, v)
		if !num.Finite(denom) {
			return s.fail(ErrNonFinite)
		}
		if denom == 0 {
			return s.stop(ErrBreakdown)
		}
		alpha = rho / denom
		if !num.Finite(alpha) {
			return s.fail(ErrNonFinite)
		}
		for i, r := range s.r {
			mid[i] = r - alpha*v[i]
		}
		mn := num.Norm(mid)
		if !num.FiniteReal(mn) {
			return s.fail(ErrNonFinite)
		}
		if mn <= s.tol {
			addScaled(s.result.X, y, alpha)
			copy(s.r, mid)
			s.result.Iterations++
			done, again, err := s.check()
			if err != nil {
				return s.fail(err)
			}
			if done {
				return s.success()
			}
			restart = again
			rhoOld = rho
			// On a false apparent convergence the true-residual restart is mandatory.
			continue
		}
		if err := s.prec(z, mid); err != nil {
			return s.fail(err)
		}
		if err := s.matvec(t, z); err != nil {
			return s.fail(err)
		}
		tt := num.Dot(t, t)
		if !num.Finite(tt) {
			return s.fail(ErrNonFinite)
		}
		if tt == 0 {
			return s.stop(ErrBreakdown)
		}
		omega = num.Dot(t, mid) / tt
		if !num.Finite(omega) {
			return s.fail(ErrNonFinite)
		}
		if omega == 0 {
			return s.stop(ErrBreakdown)
		}
		addScaled(s.result.X, y, alpha)
		addScaled(s.result.X, z, omega)
		for i, mi := range mid {
			s.r[i] = mi - omega*t[i]
		}
		s.result.Iterations++
		done, again, err := s.check()
		if err != nil {
			return s.fail(err)
		}
		if done {
			return s.success()
		}
		restart = again
		rhoOld = rho
	}
	return s.stop(ErrNoConvergence)
}
