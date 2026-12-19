package cpu

import (
	"context"
	"math"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/lapack"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Widen only scalar diagnostics and reflector construction; stored factors
// and arithmetic updates retain the selected numerical precision.
func lapackWide[T vector.Number](v T) complex128 {
	switch x := any(v).(type) {
	case float32:
		return complex(float64(x), 0)
	case float64:
		return complex(x, 0)
	case complex64:
		return complex128(x)
	default:
		return any(v).(complex128)
	}
}
func lapackCast[T vector.Number](v complex128) T {
	switch any(*new(T)).(type) {
	case float32:
		return any(float32(real(v))).(T)
	case float64:
		return any(real(v)).(T)
	case complex64:
		return any(complex64(v)).(T)
	default:
		return any(v).(T)
	}
}
func lapackFinite[T vector.Number](v T) bool {
	z := lapackWide(v)
	return !math.IsNaN(real(z)) && !math.IsNaN(imag(z)) && !math.IsInf(real(z), 0) && !math.IsInf(imag(z), 0)
}
func lapackLU[T vector.Number](ctx context.Context, a view.Matrix[T], piv view.Vector[int64]) error {
	m, n := a.Rows(), a.Cols()
	singular := false
	for k := 0; k < min(m, n); k++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		p := k
		best := -1.0
		for i := k; i < m; i++ {
			v := a.At(i, k)
			if !lapackFinite(v) {
				return lapack.ErrNonFinite
			}
			mag := blasAbs(v)
			if mag > best {
				p, best = i, mag
			}
		}
		piv.Set(k, int64(p))
		if p != k {
			for j := 0; j < n; j++ {
				u, v := a.At(k, j), a.At(p, j)
				a.Set(k, j, v)
				a.Set(p, j, u)
			}
		}
		d := a.At(k, k)
		if d == 0 {
			singular = true
			continue
		}
		for i := k + 1; i < m; i++ {
			l := a.At(i, k) / d
			a.Set(i, k, l)
			for j := k + 1; j < n; j++ {
				a.Set(i, j, a.At(i, j)-l*a.At(k, j))
			}
		}
	}
	if singular {
		return lapack.ErrSingular
	}
	return nil
}
func lapackCheckLU[T vector.Number](ctx context.Context, a view.Matrix[T], piv view.Vector[int64]) error {
	for i := 0; i < a.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		p := piv.At(i)
		if p < int64(i) || p >= int64(a.Rows()) {
			return lapack.ErrInvalidPivot
		}
		d := a.At(i, i)
		if d == 0 {
			return lapack.ErrSingular
		}
		if !lapackFinite(d) {
			return lapack.ErrNonFinite
		}
	}
	return nil
}
func identity[T vector.Number](a view.Matrix[T]) {
	for i := 0; i < a.Rows(); i++ {
		for j := 0; j < a.Cols(); j++ {
			v := T(0)
			if i == j {
				v = T(1)
			}
			a.Set(i, j, v)
		}
	}
}
func lapackSolveLU[T vector.Number](ctx context.Context, a, b view.Matrix[T], piv view.Vector[int64], trans linalg.Transpose) error {
	n := a.Rows()
	for col := 0; col < b.Cols(); col++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		swap := func(i int) {
			p := int(piv.At(i))
			if p != i {
				v, w := b.At(i, col), b.At(p, col)
				b.Set(i, col, w)
				b.Set(p, col, v)
			}
		}
		if trans == linalg.NoTrans {
			for i := 0; i < n; i++ {
				swap(i)
			}
			for i := 0; i < n; i++ {
				v := b.At(i, col)
				for j := 0; j < i; j++ {
					v -= a.At(i, j) * b.At(j, col)
				}
				b.Set(i, col, v)
			}
			for i := n - 1; i >= 0; i-- {
				v := b.At(i, col)
				for j := i + 1; j < n; j++ {
					v -= a.At(i, j) * b.At(j, col)
				}
				b.Set(i, col, v/a.At(i, i))
			}
		} else {
			at := func(i, j int) T {
				v := a.At(j, i)
				if trans == linalg.ConjTrans {
					return conjugate(v)
				}
				return v
			}
			for i := 0; i < n; i++ {
				v := b.At(i, col)
				for j := 0; j < i; j++ {
					v -= at(i, j) * b.At(j, col)
				}
				b.Set(i, col, v/at(i, i))
			}
			for i := n - 1; i >= 0; i-- {
				v := b.At(i, col)
				for j := i + 1; j < n; j++ {
					v -= at(i, j) * b.At(j, col)
				}
				b.Set(i, col, v)
			}
			for i := n - 1; i >= 0; i-- {
				swap(i)
			}
		}
	}
	return ctx.Err()
}
func lapackCholAt[T vector.Number](a view.Matrix[T], i, j int, tri linalg.Triangle) T {
	if tri == linalg.Upper {
		return conjugate(a.At(j, i))
	}
	return a.At(i, j)
}
func lapackCholSet[T vector.Number](a view.Matrix[T], i, j int, tri linalg.Triangle, v T) {
	if tri == linalg.Upper {
		a.Set(j, i, conjugate(v))
	} else {
		a.Set(i, j, v)
	}
}
func lapackCholesky[T vector.Number](ctx context.Context, a view.Matrix[T], tri linalg.Triangle) error {
	n := a.Rows()
	for j := 0; j < n; j++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		// Diagonal imaginary storage is ignored, even when it is NaN.
		d := real(lapackWide(a.At(j, j)))
		for k := 0; k < j; k++ {
			v := lapackWide(lapackCholAt(a, j, k, tri))
			d -= real(v)*real(v) + imag(v)*imag(v)
		}
		if !(d > 0) || math.IsInf(d, 0) {
			return lapack.ErrNotPositiveDefinite
		}
		dj := lapackCast[T](complex(math.Sqrt(d), 0))
		lapackCholSet(a, j, j, tri, dj)
		for i := j + 1; i < n; i++ {
			v := lapackCholAt(a, i, j, tri)
			for k := 0; k < j; k++ {
				v -= lapackCholAt(a, i, k, tri) * conjugate(lapackCholAt(a, j, k, tri))
			}
			lapackCholSet(a, i, j, tri, v/dj)
		}
	}
	return nil
}
func lapackCheckChol[T vector.Number](ctx context.Context, a view.Matrix[T]) error {
	for i := 0; i < a.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		v := lapackWide(a.At(i, i))
		if !(real(v) > 0) || imag(v) != 0 || math.IsInf(real(v), 0) {
			return lapack.ErrNotPositiveDefinite
		}
	}
	return nil
}
func lapackSolveChol[T vector.Number](ctx context.Context, a, b view.Matrix[T], tri linalg.Triangle) error {
	n := a.Rows()
	for c := 0; c < b.Cols(); c++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		for i := 0; i < n; i++ {
			v := b.At(i, c)
			for j := 0; j < i; j++ {
				v -= lapackCholAt(a, i, j, tri) * b.At(j, c)
			}
			b.Set(i, c, v/lapackCholAt(a, i, i, tri))
		}
		for i := n - 1; i >= 0; i-- {
			v := b.At(i, c)
			for j := i + 1; j < n; j++ {
				v -= conjugate(lapackCholAt(a, j, i, tri)) * b.At(j, c)
			}
			b.Set(i, c, v/conjugate(lapackCholAt(a, i, i, tri)))
		}
	}
	return ctx.Err()
}
func lapackTriInverse[T vector.Number](ctx context.Context, a, b view.Matrix[T], opts linalg.TriangularOptions) error {
	n := a.Rows()
	if opts.Diagonal == linalg.NonUnit {
		for i := 0; i < n; i++ {
			d := a.At(i, i)
			if d == 0 {
				return lapack.ErrSingular
			}
			if !lapackFinite(d) {
				return lapack.ErrNonFinite
			}
		}
	}
	identity(b)
	upper := opts.Triangle == linalg.Upper
	if opts.Trans != linalg.NoTrans {
		upper = !upper
	}
	at := func(i, j int) T {
		if opts.Trans != linalg.NoTrans {
			i, j = j, i
		}
		v := a.At(i, j)
		if opts.Trans == linalg.ConjTrans {
			return conjugate(v)
		}
		return v
	}
	for c := 0; c < n; c++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		for step := 0; step < n; step++ {
			i, lo, hi := step, 0, step
			if upper {
				i = n - 1 - step
				lo, hi = i+1, n
			}
			v := b.At(i, c)
			for j := lo; j < hi; j++ {
				v -= at(i, j) * b.At(j, c)
			}
			if opts.Diagonal == linalg.NonUnit {
				v /= at(i, i)
			}
			b.Set(i, c, v)
		}
	}
	return ctx.Err()
}
func registerLapackPair[F any](r *dispatch.Registry, key dispatch.Key, p lapack.OperationPair[F], f F) error {
	if err := register(r, p.Sync, key, f); err != nil {
		return err
	}
	return register(r, p.Async, key, f)
}
func registerLAPACK[T vector.Number](r *dispatch.Registry, o lapack.Operations[T]) error {
	key := dispatch.Key{Device: device.KindCPU, DType: view.DTypeOf[T](), Layout: descriptor.Strided}
	for _, p := range []struct {
		op                     lapack.OperationPair[lapack.LUKernel[T]]
		factor, solve, inverse bool
	}{{o.GETRFOp, true, false, false}, {o.GETRSOp, false, true, false}, {o.GESVOp, true, true, false}, {o.GETRIOp, false, true, true}} {
		f := lapack.LUKernel[T](func(c context.Context, _ compute.KernelContext, a, b view.Matrix[T], piv view.Vector[int64], trans linalg.Transpose) error {
			if p.factor {
				if err := lapackLU(c, a, piv); err != nil {
					return err
				}
			}
			if !p.solve {
				return nil
			}
			if err := lapackCheckLU(c, a, piv); err != nil {
				return err
			}
			if p.inverse {
				identity(b)
			}
			return lapackSolveLU(c, a, b, piv, trans)
		})
		if err := registerLapackPair(r, key, p.op, f); err != nil {
			return err
		}
	}
	for _, p := range []struct {
		op                     lapack.OperationPair[lapack.CholeskyKernel[T]]
		factor, solve, inverse bool
	}{{o.POTRFOp, true, false, false}, {o.POTRSOp, false, true, false}, {o.POSVOp, true, true, false}, {o.POTRIOp, false, true, true}} {
		f := lapack.CholeskyKernel[T](func(c context.Context, _ compute.KernelContext, a, b view.Matrix[T], tri linalg.Triangle) error {
			if p.factor {
				if err := lapackCholesky(c, a, tri); err != nil {
					return err
				}
			}
			if !p.solve {
				return nil
			}
			if err := lapackCheckChol(c, a); err != nil {
				return err
			}
			if p.inverse {
				identity(b)
			}
			return lapackSolveChol(c, a, b, tri)
		})
		if err := registerLapackPair(r, key, p.op, f); err != nil {
			return err
		}
	}
	if err := registerLapackPair(r, key, o.TRTRIOp, lapack.TriangularKernel[T](func(c context.Context, _ compute.KernelContext, a, b view.Matrix[T], opts linalg.TriangularOptions) error {
		return lapackTriInverse(c, a, b, opts)
	})); err != nil {
		return err
	}
	if err := registerHouseholder(r, key, o); err != nil {
		return err
	}
	return registerSpectral(r, key, o)
}
