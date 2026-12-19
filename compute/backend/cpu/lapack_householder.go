package cpu

import (
	"context"
	"math"

	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/lapack"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// A virtual QR on A (QR) or A^H (LQ) avoids materializing a transposed copy.
type reflectorMatrix[T vector.Number] struct {
	a  view.Matrix[T]
	lq bool
}

func (a reflectorMatrix[T]) rows() int {
	if a.lq {
		return a.a.Cols()
	}
	return a.a.Rows()
}
func (a reflectorMatrix[T]) cols() int {
	if a.lq {
		return a.a.Rows()
	}
	return a.a.Cols()
}
func (a reflectorMatrix[T]) at(i, j int) T {
	if a.lq {
		return conjugate(a.a.At(j, i))
	}
	return a.a.At(i, j)
}
func (a reflectorMatrix[T]) set(i, j int, v T) {
	if a.lq {
		a.a.Set(j, i, conjugate(v))
	} else {
		a.a.Set(i, j, v)
	}
}
func (a reflectorMatrix[T]) factor(ctx context.Context, tau view.Vector[T]) error {
	return a.factorPivoted(ctx, tau, view.Vector[int64]{})
}
func (a reflectorMatrix[T]) factorPivoted(ctx context.Context, tau view.Vector[T], piv view.Vector[int64]) error {
	m, n := a.rows(), a.cols()
	if piv.Valid() {
		for i := 0; i < n; i++ {
			piv.Set(i, int64(i))
		}
	}
	for k := 0; k < min(m, n); k++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if piv.Valid() {
			p, best := k, -1.0
			for j := k; j < n; j++ {
				norm := 0.0
				for i := k; i < m; i++ {
					z := lapackWide(a.at(i, j))
					norm = math.Hypot(norm, real(z))
					norm = math.Hypot(norm, imag(z))
				}
				if math.IsNaN(norm) {
					return lapack.ErrNonFinite
				}
				if norm > best {
					p, best = j, norm
				}
			}
			if p != k {
				swapColumns(a, k, p)
				i, j := piv.At(k), piv.At(p)
				piv.Set(k, j)
				piv.Set(p, i)
			}
		}
		alpha := lapackWide(a.at(k, k))
		scale := max(math.Abs(real(alpha)), math.Abs(imag(alpha)))
		tail := false
		for i := k + 1; i < m; i++ {
			z := lapackWide(a.at(i, k))
			scale = max(scale, math.Abs(real(z)), math.Abs(imag(z)))
			tail = tail || z != 0
		}
		if math.IsInf(scale, 0) || math.IsNaN(scale) {
			return lapack.ErrNonFinite
		}
		if !tail && imag(alpha) == 0 {
			tau.Set(k, 0)
			continue
		}
		// Scale each component before accumulating squares, including
		// subnormals. beta is real even for complex LAPACK reflectors.
		as := complex(real(alpha)/scale, imag(alpha)/scale)
		ss := real(as)*real(as) + imag(as)*imag(as)
		for i := k + 1; i < m; i++ {
			z := lapackWide(a.at(i, k))
			r, v := real(z)/scale, imag(z)/scale
			ss += r*r + v*v
		}
		bs := -math.Copysign(math.Sqrt(ss), real(alpha))
		beta := scale * bs
		t := lapackCast[T](1 - as/complex(bs, 0))
		den := as - complex(bs, 0)
		d := lapackCast[T](complex(beta, 0))
		if !lapackFinite(d) || d == 0 {
			return lapack.ErrNonFinite
		}
		for i := k + 1; i < m; i++ {
			z := lapackWide(a.at(i, k))
			a.set(i, k, lapackCast[T](complex(real(z)/scale, imag(z)/scale)/den))
		}
		tau.Set(k, t)
		a.set(k, k, d)
		// H^H times the trailing matrix. Only the reflector tail is stored.
		tc := conjugate(t)
		for j := k + 1; j < n; j++ {
			v := a.at(k, j)
			for i := k + 1; i < m; i++ {
				v += conjugate(a.at(i, k)) * a.at(i, j)
			}
			v *= tc
			a.set(k, j, a.at(k, j)-v)
			for i := k + 1; i < m; i++ {
				a.set(i, j, a.at(i, j)-a.at(i, k)*v)
			}
		}
	}
	return nil
}

// apply forms the requested product without explicitly forming Q. For LQ,
// Q is the adjoint of the virtual QR Q. Plain transpose conjugates v.
func (a reflectorMatrix[T]) apply(ctx context.Context, b view.Matrix[T], tau view.Vector[T], opts lapack.QOptions) error {
	reverse, conjT, conjV := false, false, false
	if !a.lq {
		reverse = opts.Trans != linalg.NoTrans
		conjT = opts.Trans == linalg.ConjTrans
		conjV = opts.Trans == linalg.Trans
	} else {
		reverse = opts.Trans == linalg.NoTrans
		conjT = opts.Trans != linalg.ConjTrans
		conjV = opts.Trans == linalg.Trans
	}
	if opts.Side == linalg.Left {
		reverse = !reverse
	}
	dim := a.rows()
	for s := 0; s < tau.Len(); s++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		k := s
		if reverse {
			k = tau.Len() - 1 - s
		}
		t := tau.At(k)
		if conjT {
			t = conjugate(t)
		}
		if t == 0 {
			continue
		}
		v := func(i int) T {
			z := a.at(i, k)
			if conjV {
				return conjugate(z)
			}
			return z
		}
		if opts.Side == linalg.Left {
			for j := 0; j < b.Cols(); j++ {
				sum := b.At(k, j)
				for i := k + 1; i < dim; i++ {
					sum += conjugate(v(i)) * b.At(i, j)
				}
				sum *= t
				b.Set(k, j, b.At(k, j)-sum)
				for i := k + 1; i < dim; i++ {
					b.Set(i, j, b.At(i, j)-v(i)*sum)
				}
			}
		} else {
			for i := 0; i < b.Rows(); i++ {
				sum := b.At(i, k)
				for j := k + 1; j < dim; j++ {
					sum += b.At(i, j) * v(j)
				}
				sum *= t
				b.Set(i, k, b.At(i, k)-sum)
				for j := k + 1; j < dim; j++ {
					b.Set(i, j, b.At(i, j)-sum*conjugate(v(j)))
				}
			}
		}
	}
	return nil
}
func lapackGELS[T vector.Number](ctx context.Context, a, b view.Matrix[T], tau view.Vector[T]) error {
	m, n := a.Rows(), a.Cols()
	q := reflectorMatrix[T]{a, m < n}
	if err := q.factor(ctx, tau); err != nil {
		return err
	}
	for i := 0; i < min(m, n); i++ {
		d := a.At(i, i)
		if d == 0 {
			return lapack.ErrRankDeficient
		}
		if !lapackFinite(d) {
			return lapack.ErrNonFinite
		}
	}
	opts := lapack.QOptions{Side: linalg.Left, Trans: linalg.ConjTrans}
	if m >= n {
		if err := q.apply(ctx, b, tau, opts); err != nil {
			return err
		}
		for c := 0; c < b.Cols(); c++ {
			for i := n - 1; i >= 0; i-- {
				v := b.At(i, c)
				for j := i + 1; j < n; j++ {
					v -= a.At(i, j) * b.At(j, c)
				}
				b.Set(i, c, v/a.At(i, i))
			}
		}
	} else {
		for c := 0; c < b.Cols(); c++ {
			for i := 0; i < m; i++ {
				v := b.At(i, c)
				for j := 0; j < i; j++ {
					v -= a.At(i, j) * b.At(j, c)
				}
				b.Set(i, c, v/a.At(i, i))
			}
			for i := m; i < n; i++ {
				b.Set(i, c, 0)
			}
		}
		if err := q.apply(ctx, b, tau, opts); err != nil {
			return err
		}
	}
	return ctx.Err()
}
func registerHouseholder[T vector.Number](r *dispatch.Registry, key dispatch.Key, o lapack.Operations[T]) error {
	if err := registerLapackPair(r, key, o.GEQP3Op, lapack.PivotedQRKernel[T](func(c context.Context, _ compute.KernelContext, a view.Matrix[T], tau view.Vector[T], piv view.Vector[int64]) error {
		return (reflectorMatrix[T]{a: a}).factorPivoted(c, tau, piv)
	})); err != nil {
		return err
	}

	for _, p := range []struct {
		op   lapack.OperationPair[lapack.QRKernel[T]]
		lq   bool
		mode int
	}{
		{o.GEQRFOp, false, 0}, {o.GELQFOp, true, 0}, {o.ORGQROp, false, 1}, {o.ORGLQOp, true, 1},
		{o.ORMQROp, false, 2}, {o.ORMLQOp, true, 2}, {o.GELSOp, false, 3},
	} {
		f := lapack.QRKernel[T](func(c context.Context, _ compute.KernelContext, a, b view.Matrix[T], tau view.Vector[T], opts lapack.QOptions) error {
			q := reflectorMatrix[T]{a, p.lq}
			switch p.mode {
			case 0:
				return q.factor(c, tau)
			case 1:
				identity(b)
				opts = lapack.QOptions{Side: linalg.Left}
				if p.lq {
					opts.Side = linalg.Right
				}
				return q.apply(c, b, tau, opts)
			case 2:
				return q.apply(c, b, tau, opts)
			default:
				return lapackGELS(c, a, b, tau)
			}
		})
		if err := registerLapackPair(r, key, p.op, f); err != nil {
			return err
		}
	}
	return nil
}
