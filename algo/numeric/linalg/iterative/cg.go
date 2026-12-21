package iterative

import "go-toolkit/algo/numeric/internal/num"

func (s *solver[T]) cg() (Result[T], error) {
	z, p, q := make([]T, s.n), make([]T, s.n), make([]T, s.n)
	rhoOld := 0.
	restart := true
	for s.result.Iterations < s.o.MaxIterations {
		if err := s.prec(z, s.r); err != nil {
			return s.fail(err)
		}
		rho, err := positiveInner(s.r, z)
		if err != nil {
			return s.stop(err)
		}
		if restart {
			copy(p, z)
			restart = false
		} else {
			beta := realT[T](rho / rhoOld)
			for i, v := range z {
				p[i] = v + beta*p[i]
			}
		}
		if err = s.matvec(q, p); err != nil {
			return s.fail(err)
		}
		curvature, err := positiveInner(p, q)
		if err != nil {
			return s.stop(err)
		}
		alpha := realT[T](rho / curvature)
		if !num.Finite(alpha) {
			return s.fail(ErrNonFinite)
		}
		addScaled(s.result.X, p, alpha)
		addScaled(s.r, q, -alpha)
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
