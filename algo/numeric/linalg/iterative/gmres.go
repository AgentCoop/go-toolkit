package iterative

import (
	"go-toolkit/algo/numeric/internal/num"
	"math"
)

// rotation returns a real c and complex-compatible q such that
// [c q; -conj(q) c] applied to [a;b] zeros the second coordinate.
func rotation[T Scalar](a, b T) (c float64, q T) {
	aa, bb := num.Abs(a), num.Abs(b)
	if bb == 0 {
		return 1, 0
	}
	h := hypot(aa, bb)
	phase := realT[T](1)
	if aa != 0 {
		phase = divideReal(a, aa)
	}
	return aa / h, phase * num.Conj(divideReal(b, h))
}
func rotate[T Scalar](c float64, q, a, b T) (T, T) {
	ct := realT[T](c)
	return ct*a + q*b, -num.Conj(q)*a + ct*b
}

func (s *solver[T]) gmres() (Result[T], error) {
	m, n := s.o.Restart, s.n
	basis := make([]T, (m+1)*n)
	pre := make([]T, m*n)
	v := func(j int) []T { return basis[j*n : (j+1)*n] }
	z := func(j int) []T { return pre[j*n : (j+1)*n] }
	h := make([]T, m*(m+1))
	col := func(j int) []T { return h[j*(m+1) : (j+1)*(m+1)] }
	g := make([]T, m+1)
	cs := make([]float64, m)
	sn := make([]T, m)
	y := make([]T, m)
	for s.result.Iterations < s.o.MaxIterations {
		beta := num.Norm(s.r)
		if !num.FiniteReal(beta) {
			return s.fail(ErrNonFinite)
		}
		if beta == 0 {
			return s.stop(ErrBreakdown)
		}
		normalize(v(0), s.r, beta)
		clear(h)
		clear(g)
		g[0] = realT[T](beta)
		k := 0
		happy := false
		for j := 0; j < m && s.result.Iterations < s.o.MaxIterations; j++ {
			if err := s.prec(z(j), v(j)); err != nil {
				return s.fail(err)
			}
			w := v(j + 1)
			if err := s.matvec(w, z(j)); err != nil {
				return s.fail(err)
			}
			initial := num.Norm(w)
			// Twice-modified Gram-Schmidt limits loss of orthogonality.
			for pass := 0; pass < 2; pass++ {
				for i := 0; i <= j; i++ {
					hij := num.Dot(v(i), w)
					col(j)[i] += hij
					addScaled(w, v(i), -hij)
				}
			}
			next := num.Norm(w)
			if !num.FiniteReal(initial) || !num.FiniteReal(next) || !num.AllFinite(col(j)) {
				return s.fail(ErrNonFinite)
			}
			happy = next == 0 || next <= initial*(16*(math.Nextafter(1, 2)-1))
			if happy {
				col(j)[j+1] = 0
			} else {
				col(j)[j+1] = realT[T](next)
				normalize(w, w, next)
			}
			for i := 0; i < j; i++ {
				c := col(j)
				c[i], c[i+1] = rotate(cs[i], sn[i], c[i], c[i+1])
			}
			c := col(j)
			cs[j], sn[j] = rotation(c[j], c[j+1])
			c[j], c[j+1] = rotate(cs[j], sn[j], c[j], c[j+1])
			g[j], g[j+1] = rotate(cs[j], sn[j], g[j], g[j+1])
			if !num.AllFinite(c) || !num.AllFinite(g) {
				return s.fail(ErrNonFinite)
			}
			k = j + 1
			s.result.Iterations++
			if num.Abs(g[k]) <= s.tol || happy {
				break
			}
		}
		// Recover the least-squares solution from the triangular QR factor.
		for i := k - 1; i >= 0; i-- {
			if err := s.ctx.Err(); err != nil {
				return s.fail(err)
			}
			yi := g[i]
			for j := i + 1; j < k; j++ {
				yi -= col(j)[i] * y[j]
			}
			if col(i)[i] == 0 {
				return s.stop(ErrBreakdown)
			}
			y[i] = yi / col(i)[i]
		}
		if !num.AllFinite(y[:k]) {
			return s.fail(ErrNonFinite)
		}
		for j := 0; j < k; j++ {
			addScaled(s.result.X, z(j), y[j])
		}
		if err := s.residual(s.r); err != nil {
			return s.fail(err)
		}
		if s.result.ResidualNorm <= s.tol {
			return s.success()
		}
		if happy {
			return s.stop(ErrBreakdown)
		}
		if s.result.Iterations < s.o.MaxIterations {
			s.result.Restarts++
		}
	}
	return s.stop(ErrNoConvergence)
}
