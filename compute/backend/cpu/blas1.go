package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

func blasAbs[T vector.Number](v T) float64 {
	switch t := any(v).(type) {
	case float32:
		return math.Abs(float64(t))
	case float64:
		return math.Abs(t)
	case complex64:
		return math.Abs(float64(real(t))) + math.Abs(float64(imag(t)))
	case complex128:
		return math.Abs(real(t)) + math.Abs(imag(t))
	}
	panic("invalid BLAS dtype")
}
func registerBLAS1[T vector.Number](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, workers int) error {
	if err := registerResidentRotations(r, o, key, workers); err != nil {
		return err
	}
	rotate := vector.RotationKernel[T](func(ctx context.Context, _ compute.KernelContext, x, y view.Vector[T], a, b, c, d T) error {
		return elementwiseBlocks(ctx, x.Len(), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				u, v := x.At(i), y.At(i)
				x.Set(i, a*u+b*v)
				y.Set(i, c*u+d*v)
			}
		})
	})
	for _, op := range []dispatch.Operation[vector.RotationKernel[T]]{o.RotateOp, o.RotateAsyncOp} {
		if err := register(r, op, key, rotate); err != nil {
			return err
		}
	}
	asum := vector.NormKernel[T](func(ctx context.Context, _ compute.KernelContext, x view.Vector[T]) (float64, error) {
		return reduceBlocks(ctx, x.Len(), workers, func(a *float64, lo, hi int) {
			for i := lo; i < hi; i++ {
				*a += blasAbs(x.At(i))
			}
		}, func(a *float64, b float64) { *a += b })
	})
	if err := register(r, o.ASUMOp, key, asum); err != nil {
		return err
	}
	if err := register(r, o.ASUMAsyncOp, key, vector.NormIntoKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T], out view.Vector[float64]) error {
		v, err := asum(c, k, x)
		if err == nil {
			out.Set(0, v)
		}
		return err
	})); err != nil {
		return err
	}
	iamax := vector.IAMAXKernel[T](func(ctx context.Context, _ compute.KernelContext, x view.Vector[T]) (int, error) {
		type state struct {
			value float64
			index int
			valid bool
		}
		merge := func(a *state, b state) {
			if !b.valid {
				return
			}
			an, bn := math.IsNaN(a.value), math.IsNaN(b.value)
			if !a.valid || bn && !an || bn == an && (bn && b.index < a.index || !bn && (b.value > a.value || b.value == a.value && b.index < a.index)) {
				*a = b
			}
		}
		a, err := reduceBlocks(ctx, x.Len(), workers, func(a *state, lo, hi int) {
			for i := lo; i < hi; i++ {
				merge(a, state{blasAbs(x.At(i)), i, true})
			}
		}, merge)
		return a.index, err
	})
	if err := register(r, o.IAMAXOp, key, iamax); err != nil {
		return err
	}
	if err := register(r, o.IAMAXAsyncOp, key, vector.IAMAXIntoKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T], out view.Vector[int64]) error {
		v, err := iamax(c, k, x)
		if err == nil {
			out.Set(0, int64(v))
		}
		return err
	})); err != nil {
		return err
	}
	if view.DTypeOf[T]().IsComplex() {
		f := vector.RealScaleKernel[T](func(ctx context.Context, _ compute.KernelContext, x view.Vector[T], a float64) error {
			return elementwiseBlocks(ctx, x.Len(), workers, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					switch z := any(x.At(i)).(type) {
					case complex64:
						x.Set(i, any(complex(real(z)*float32(a), imag(z)*float32(a))).(T))
					case complex128:
						x.Set(i, any(complex(real(z)*a, imag(z)*a)).(T))
					}
				}
			})
		})
		if err := register(r, o.RealScaleOp, key, f); err != nil {
			return err
		}
		if err := register(r, o.RealScaleAsyncOp, key, f); err != nil {
			return err
		}
	}
	if _, ok := any(*new(T)).(float32); ok {
		dot := vector.MixedDotKernel[T](func(ctx context.Context, _ compute.KernelContext, x, y view.Vector[T]) (float64, error) {
			return reduceBlocks(ctx, x.Len(), workers, func(a *float64, lo, hi int) {
				for i := lo; i < hi; i++ {
					*a += float64(any(x.At(i)).(float32)) * float64(any(y.At(i)).(float32))
				}
			}, func(a *float64, b float64) { *a += b })
		})
		if err := register(r, o.DSDOTOp, key, dot); err != nil {
			return err
		}
		if err := register(r, o.DSDOTAsyncOp, key, vector.DSDOTIntoKernel[T](func(c context.Context, k compute.KernelContext, x, y view.Vector[T], out view.Vector[float64]) error {
			d, err := dot(c, k, x, y)
			if err == nil {
				out.Set(0, d)
			}
			return err
		})); err != nil {
			return err
		}
		return register(r, o.SDSDOTAsyncOp, key, vector.SDSDOTIntoKernel[T](func(c context.Context, k compute.KernelContext, x, y view.Vector[T], out view.Vector[float32], bias float32) error {
			d, err := dot(c, k, x, y)
			if err == nil {
				out.Set(0, float32(d+float64(bias)))
			}
			return err
		}))
	}
	return nil
}
