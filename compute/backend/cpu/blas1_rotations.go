package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

func rotationScalar[T vector.Number](r float64) T {
	switch any(*new(T)).(type) {
	case float32:
		return any(float32(r)).(T)
	case float64:
		return any(r).(T)
	case complex64:
		return any(complex(float32(r), 0)).(T)
	default:
		return any(complex(r, 0)).(T)
	}
}
func registerResidentRotations[T vector.Number](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, w int) error {
	g := vector.RotationGeneratorKernel[T](func(c context.Context, _ compute.KernelContext, out, in view.Vector[T]) error {
		if err := c.Err(); err != nil {
			return err
		}
		v := vector.ROTG(in.At(0), in.At(1))
		out.Set(0, rotationScalar[T](v.C))
		out.Set(1, v.S)
		out.Set(2, v.R)
		out.Set(3, v.Z)
		return nil
	})
	if err := registerPair(r, key, o.ROTGIntoOp.Sync, o.ROTGIntoOp.Async, g); err != nil {
		return err
	}
	apply := vector.ResidentRotationKernel[T](func(c context.Context, _ compute.KernelContext, x, y, p view.Vector[T]) error {
		a, b := realPart(p.At(0)), p.At(1)
		return elementwiseBlocks(c, x.Len(), w, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				u, v := x.At(i), y.At(i)
				x.Set(i, scaleReal(u, a)+b*v)
				y.Set(i, scaleReal(v, a)-conjugate(b)*u)
			}
		})
	})
	if err := registerPair(r, key, o.ROTFromOp.Sync, o.ROTFromOp.Async, apply); err != nil {
		return err
	}
	if view.DTypeOf[T]().IsComplex() {
		return nil
	}
	mg := vector.RotationGeneratorKernel[T](func(c context.Context, _ compute.KernelContext, out, in view.Vector[T]) error {
		if err := c.Err(); err != nil {
			return err
		}
		d1, _ := ewParts(in.At(0))
		d2, _ := ewParts(in.At(1))
		x1, _ := ewParts(in.At(2))
		y1, _ := ewParts(in.At(3))
		a, b, x, h, err := vector.ROTMG(d1, d2, x1, y1)
		if err != nil {
			return err
		}
		vals := [7]float64{a, b, x, h.H11, h.H12, h.H21, h.H22}
		var converted [7]T
		for i, v := range vals {
			converted[i] = rotationScalar[T](v)
			u, _ := ewParts(converted[i])
			if math.IsNaN(u) || math.IsInf(u, 0) {
				return vector.ErrRotation
			}
		}
		for i, v := range converted {
			out.Set(i, v)
		}
		return nil
	})
	if err := registerPair(r, key, o.ROTMGIntoOp.Sync, o.ROTMGIntoOp.Async, mg); err != nil {
		return err
	}
	m := vector.ResidentRotationKernel[T](func(c context.Context, _ compute.KernelContext, x, y, p view.Vector[T]) error {
		a, b, d, f := p.At(3), p.At(4), p.At(5), p.At(6)
		return elementwiseBlocks(c, x.Len(), w, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				u, v := x.At(i), y.At(i)
				x.Set(i, a*u+b*v)
				y.Set(i, d*u+f*v)
			}
		})
	})
	return registerPair(r, key, o.ROTMFromOp.Sync, o.ROTMFromOp.Async, m)
}
