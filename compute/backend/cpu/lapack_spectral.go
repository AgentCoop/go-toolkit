package cpu

import (
	"context"
	"math"
	"math/cmplx"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/lapack"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func componentMax(z complex128) float64 { return max(math.Abs(real(z)), math.Abs(imag(z))) }
func scaledComplex(z complex128, scale float64) complex128 {
	return complex(real(z)/scale, imag(z)/scale)
}

// Stable Jacobi tangent. Avoid forming a potentially infinite cotangent.
func jacobiRotation(delta, g float64) (float64, float64, float64) {
	if g == 0 {
		return 1, 0, 0
	}
	t := math.Copysign(2*g/(math.Abs(delta)+math.Hypot(delta, 2*g)), delta)
	c := 1 / math.Hypot(1, t)
	return c, t * c, t
}
func jacobiColumns[T vector.Number](a reflectorMatrix[T], p, q int, c, s float64, phase complex128) {
	for i := 0; i < a.rows(); i++ {
		u, v := lapackWide(a.at(i, p)), lapackWide(a.at(i, q))
		a.set(i, p, lapackCast[T](complex(c, 0)*u-complex(s, 0)*cmplx.Conj(phase)*v))
		a.set(i, q, lapackCast[T](complex(s, 0)*phase*u+complex(c, 0)*v))
	}
}
func eigenJacobi[T vector.Number](ctx context.Context, a, z view.Matrix[T], w view.Vector[float64], tri linalg.Triangle, opts lapack.JacobiOptions) error {
	n := a.Rows()
	scale := 0.0
	// Read only the indicated triangle; diagonal imaginary storage is ignored.
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		for j := 0; j <= i; j++ {
			v := lapackWide(lapackCholAt(a, i, j, tri))
			if i == j {
				v = complex(real(v), 0)
			}
			q := componentMax(v)
			if math.IsNaN(q) || math.IsInf(q, 0) {
				return lapack.ErrNonFinite
			}
			scale = max(scale, q)
		}
	}
	if scale == 0 {
		scale = 1
	}
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			v := lapackWide(lapackCholAt(a, i, j, tri))
			if i == j {
				v = complex(real(v), 0)
			}
			v = scaledComplex(v, scale)
			a.Set(i, j, lapackCast[T](v))
			a.Set(j, i, lapackCast[T](cmplx.Conj(v)))
		}
	}
	identity(z)
	vec := reflectorMatrix[T]{a: z}
	converged := n < 2
	for sweep := 0; sweep < opts.MaxSweeps && !converged; sweep++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		converged = true
		for p := 0; p < n; p++ {
			for q := p + 1; q < n; q++ {
				g := lapackWide(a.At(p, q))
				mag := cmplx.Abs(g)
				if mag <= opts.Tolerance {
					continue
				}
				converged = false
				av, bv := real(lapackWide(a.At(p, p))), real(lapackWide(a.At(q, q)))
				c, s, t := jacobiRotation(bv-av, mag)
				phase := g / complex(mag, 0)
				for i := 0; i < n; i++ {
					if i != p && i != q {
						u, v := lapackWide(a.At(i, p)), lapackWide(a.At(i, q))
						np := complex(c, 0)*u - complex(s, 0)*cmplx.Conj(phase)*v
						nq := complex(s, 0)*phase*u + complex(c, 0)*v
						a.Set(i, p, lapackCast[T](np))
						a.Set(p, i, lapackCast[T](cmplx.Conj(np)))
						a.Set(i, q, lapackCast[T](nq))
						a.Set(q, i, lapackCast[T](cmplx.Conj(nq)))
					}
				}
				a.Set(p, p, lapackCast[T](complex(av-t*mag, 0)))
				a.Set(q, q, lapackCast[T](complex(bv+t*mag, 0)))
				a.Set(p, q, 0)
				a.Set(q, p, 0)
				jacobiColumns(vec, p, q, c, s, phase)
			}
		}
	}
	if !converged {
		// A final sweep may have eliminated the last off-diagonal entry.
		converged = true
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				if cmplx.Abs(lapackWide(a.At(i, j))) > opts.Tolerance {
					converged = false
				}
			}
		}
	}
	if !converged {
		return lapack.ErrNoConvergence
	}
	for i := 0; i < n; i++ {
		w.Set(i, real(lapackWide(a.At(i, i)))*scale)
	}
	for i := 0; i < n; i++ {
		p := i
		for j := i + 1; j < n; j++ {
			if w.At(j) < w.At(p) {
				p = j
			}
		}
		if p != i {
			a, b := w.At(i), w.At(p)
			w.Set(i, b)
			w.Set(p, a)
			for j := 0; j < n; j++ {
				v, u := z.At(j, i), z.At(j, p)
				z.Set(j, i, u)
				z.Set(j, p, v)
			}
		}
		if math.IsInf(w.At(i), 0) || math.IsNaN(w.At(i)) {
			return lapack.ErrNonFinite
		}
	}
	return ctx.Err()
}
func columnScale[T vector.Number](a reflectorMatrix[T], p int) float64 {
	s := 0.0
	for i := 0; i < a.rows(); i++ {
		s = max(s, componentMax(lapackWide(a.at(i, p))))
	}
	return s
}
func columnNorm[T vector.Number](a reflectorMatrix[T], p int) float64 {
	scale := columnScale(a, p)
	if scale == 0 {
		return 0
	}
	ss := 0.0
	for i := 0; i < a.rows(); i++ {
		z := scaledComplex(lapackWide(a.at(i, p)), scale)
		ss += real(z)*real(z) + imag(z)*imag(z)
	}
	return scale * math.Sqrt(ss)
}
func svdPair[T vector.Number](a reflectorMatrix[T], p, q int, tol float64) (float64, float64, complex128, bool) {
	sp, sq := columnScale(a, p), columnScale(a, q)
	if sp == 0 || sq == 0 {
		return 1, 0, 1, false
	}
	ap, bq := 0.0, 0.0
	var g complex128
	for i := 0; i < a.rows(); i++ {
		u, v := scaledComplex(lapackWide(a.at(i, p)), sp), scaledComplex(lapackWide(a.at(i, q)), sq)
		ap += real(u)*real(u) + imag(u)*imag(u)
		bq += real(v)*real(v) + imag(v)*imag(v)
		g += cmplx.Conj(u) * v
	}
	mag := cmplx.Abs(g)
	if mag <= tol*math.Sqrt(ap)*math.Sqrt(bq) {
		return 1, 0, 1, false
	}
	scale := max(sp, sq)
	rp, rq := sp/scale, sq/scale
	c, s, _ := jacobiRotation(bq*rq*rq-ap*rp*rp, mag*rp*rq)
	return c, s, g / complex(mag, 0), true
}
func swapColumns[T vector.Number](a reflectorMatrix[T], i, j int) {
	for k := 0; k < a.rows(); k++ {
		v, w := a.at(k, i), a.at(k, j)
		a.set(k, i, w)
		a.set(k, j, v)
	}
}

// Complete zero-singular-value columns with canonical directions orthogonal
// to the already normalized columns, using two modified Gram-Schmidt passes.
func completeColumn[T vector.Number](a reflectorMatrix[T], col int) bool {
	for basis := 0; basis < a.rows(); basis++ {
		for i := 0; i < a.rows(); i++ {
			v := T(0)
			if i == basis {
				v = T(1)
			}
			a.set(i, col, v)
		}
		for pass := 0; pass < 2; pass++ {
			for j := 0; j < col; j++ {
				var dot complex128
				for i := 0; i < a.rows(); i++ {
					dot += cmplx.Conj(lapackWide(a.at(i, j))) * lapackWide(a.at(i, col))
				}
				for i := 0; i < a.rows(); i++ {
					a.set(i, col, lapackCast[T](lapackWide(a.at(i, col))-lapackWide(a.at(i, j))*dot))
				}
			}
		}
		n := columnNorm(a, col)
		if n > 0.5/math.Sqrt(float64(a.rows())) {
			for i := 0; i < a.rows(); i++ {
				a.set(i, col, lapackCast[T](scaledComplex(lapackWide(a.at(i, col)), n)))
			}
			return true
		}
	}
	return false
}
func svdJacobi[T vector.Number](ctx context.Context, input, u, vh view.Matrix[T], sigma view.Vector[float64], opts lapack.JacobiOptions) error {
	wide := input.Rows() < input.Cols()
	a := reflectorMatrix[T]{input, wide}
	// For tall A, V is represented by VH^H; for wide A, the virtual
	// decomposition of A^H puts its right vectors directly in U.
	v := reflectorMatrix[T]{vh, true}
	if wide {
		v = reflectorMatrix[T]{u, false}
	}
	identity(v.a)
	for i := 0; i < a.rows(); i++ {
		for j := 0; j < a.cols(); j++ {
			if !lapackFinite(a.at(i, j)) {
				return lapack.ErrNonFinite
			}
		}
	}
	converged := a.cols() < 2
	for sweep := 0; sweep < opts.MaxSweeps && !converged; sweep++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		converged = true
		for p := 0; p < a.cols(); p++ {
			for q := p + 1; q < a.cols(); q++ {
				c, s, phase, rotate := svdPair(a, p, q, opts.Tolerance)
				if rotate {
					converged = false
					jacobiColumns(a, p, q, c, s, phase)
					jacobiColumns(v, p, q, c, s, phase)
				}
			}
		}
	}
	if !converged {
		converged = true
		for p := 0; p < a.cols(); p++ {
			for q := p + 1; q < a.cols(); q++ {
				_, _, _, rotate := svdPair(a, p, q, opts.Tolerance)
				if rotate {
					converged = false
				}
			}
		}
	}
	if !converged {
		return lapack.ErrNoConvergence
	}
	for j := 0; j < a.cols(); j++ {
		n := columnNorm(a, j)
		if math.IsInf(n, 0) || math.IsNaN(n) {
			return lapack.ErrNonFinite
		}
		sigma.Set(j, n)
	}
	for j := 0; j < a.cols(); j++ {
		p := j
		for k := j + 1; k < a.cols(); k++ {
			if sigma.At(k) > sigma.At(p) {
				p = k
			}
		}
		if p != j {
			r, s := sigma.At(j), sigma.At(p)
			sigma.Set(j, s)
			sigma.Set(p, r)
			swapColumns(a, j, p)
			swapColumns(v, j, p)
		}
		n := sigma.At(j)
		if n == 0 {
			if !completeColumn(a, j) {
				return lapack.ErrNoConvergence
			}
		} else {
			for i := 0; i < a.rows(); i++ {
				a.set(i, j, lapackCast[T](scaledComplex(lapackWide(a.at(i, j)), n)))
			}
		}
	}
	out := reflectorMatrix[T]{u, false}
	if wide {
		out = reflectorMatrix[T]{vh, true}
	}
	for j := 0; j < a.cols(); j++ {
		for i := 0; i < a.rows(); i++ {
			out.set(i, j, a.at(i, j))
		}
	}
	return ctx.Err()
}
func registerSpectral[T vector.Number](r *dispatch.Registry, key dispatch.Key, o lapack.Operations[T]) error {
	if err := registerLapackPair(r, key, o.SVDLeastSquaresOp, lapack.SVDLeastSquaresKernel[T](func(c context.Context, _ compute.KernelContext, u, vh, b, x view.Matrix[T], sigma view.Vector[float64], rcond float64) error {
		return solveSVD(c, u, vh, b, x, sigma, rcond)
	})); err != nil {
		return err
	}
	rankKey := key
	rankKey.DType = descriptor.Float64
	if err := registerLapackPair(r, rankKey, o.SVDRankOp, lapack.SVDRankKernel(func(c context.Context, _ compute.KernelContext, sigma view.Vector[float64], rank view.Vector[int64], rcond float64) error {
		if err := c.Err(); err != nil {
			return err
		}
		n := int64(0)
		if sigma.Len() > 0 {
			cutoff := rcond * sigma.At(0)
			for i := 0; i < sigma.Len(); i++ {
				if sigma.At(i) > cutoff {
					n++
				}
			}
		}
		rank.Set(0, n)
		return nil
	})); err != nil {
		return err
	}

	if err := registerLapackPair(r, key, o.HEEVOp, lapack.EigenKernel[T](func(c context.Context, _ compute.KernelContext, a, z view.Matrix[T], w view.Vector[float64], tri linalg.Triangle, opts lapack.JacobiOptions) error {
		return eigenJacobi(c, a, z, w, tri, opts)
	})); err != nil {
		return err
	}
	return registerLapackPair(r, key, o.GESVDOp, lapack.SVDKernel[T](func(c context.Context, _ compute.KernelContext, a, u, vh view.Matrix[T], sigma view.Vector[float64], opts lapack.JacobiOptions) error {
		return svdJacobi(c, a, u, vh, sigma, opts)
	}))
}

// SVD least-squares applies the truncated pseudoinverse. An independent
// destination permits all right-hand sides to remain unmodified. The
// CPU uses only a reusable O(k) coefficient buffer in addition to the supplied views.
func solveSVD[T vector.Number](ctx context.Context, u, vh, b, x view.Matrix[T], sigma view.Vector[float64], rcond float64) error {
	cutoff := 0.0
	if sigma.Len() > 0 {
		cutoff = rcond * sigma.At(0)
	}
	// One coefficient per singular vector and RHS, then accumulate into X.
	// The CPU can use small reusable workspace without device transfers.
	coeff := make([]complex128, sigma.Len())
	for c := 0; c < b.Cols(); c++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		for j := 0; j < sigma.Len(); j++ {
			var dot complex128
			if s := sigma.At(j); s > cutoff {
				for i := 0; i < u.Rows(); i++ {
					dot += cmplx.Conj(lapackWide(u.At(i, j))) * lapackWide(b.At(i, c))
				}
				dot = scaledComplex(dot, s)
			}
			coeff[j] = dot
		}
		for i := 0; i < x.Rows(); i++ {
			var sum complex128
			for j, w := range coeff {
				sum += cmplx.Conj(lapackWide(vh.At(j, i))) * w
			}
			x.Set(i, c, lapackCast[T](sum))
		}
	}
	return ctx.Err()
}
