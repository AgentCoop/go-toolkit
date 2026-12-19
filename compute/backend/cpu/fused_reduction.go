package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

func finite64(x float64) bool { return math.Float64bits(x)&0x7ff0000000000000 != 0x7ff0000000000000 }
func finite32(x float32) bool { return math.Float32bits(x)&0x7f800000 != 0x7f800000 }

func finiteRange[T vector.Number](c context.Context, x view.Vector[T]) (bool, error) {
	data, off := x.HostStorage()
	stride := x.Stride()
	// Specialize once per vector, not per element. Stop at the first failure.
	for lo := 0; lo < x.Len(); {
		if err := c.Err(); err != nil {
			return false, err
		}
		hi := min(lo+vectorChunk, x.Len())
		switch d := any(data).(type) {
		case []float64:
			if stride == 1 {
				for _, v := range d[off+lo : off+hi] {
					if !finite64(v) {
						return false, nil
					}
				}
			} else {
				for i := lo; i < hi; i++ {
					if !finite64(d[off+i*stride]) {
						return false, nil
					}
				}
			}
		case []float32:
			if stride == 1 {
				for _, v := range d[off+lo : off+hi] {
					if !finite32(v) {
						return false, nil
					}
				}
			} else {
				for i := lo; i < hi; i++ {
					if !finite32(d[off+i*stride]) {
						return false, nil
					}
				}
			}
		case []complex64:
			for i := lo; i < hi; i++ {
				v := d[off+i*stride]
				if !finite32(real(v)) || !finite32(imag(v)) {
					return false, nil
				}
			}
		case []complex128:
			for i := lo; i < hi; i++ {
				v := d[off+i*stride]
				if !finite64(real(v)) || !finite64(imag(v)) {
					return false, nil
				}
			}
		}
		lo = hi
	}
	if err := c.Err(); err != nil {
		return false, err
	}
	return true, nil
}
func registerFinite[T vector.Number](r *dispatch.Registry, o reduction.Core[T]) error {
	key := numericKey[T](descriptor.Strided)
	f := reduction.AllFiniteKernel[T](func(c context.Context, _ compute.KernelContext, x view.Vector[T]) (bool, error) {
		return finiteRange(c, x)
	})
	if err := register(r, o.AllFiniteOp, key, f); err != nil {
		return err
	}
	g := reduction.AllFiniteIntoKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[int64], x view.Vector[T]) error {
		v, err := finiteRange(c, x)
		if err != nil {
			return err
		}
		var q int64
		if v {
			q = 1
		}
		d.Set(0, q)
		return nil
	})
	return registerPair(r, key, o.AllFiniteIntoOp, o.AllFiniteAsyncOp, g)
}

func weightedError[T float32 | float64](c context.Context, a, b, res, atol view.Vector[T], rtol float64, workers int) (float64, error) {
	ad, ao := a.HostStorage()
	bd, bo := b.HostStorage()
	rd, ro := res.HostStorage()
	td, to := atol.HostStorage()
	as, bs, rs, ts := a.Stride(), b.Stride(), res.Stride(), atol.Stride()
	return reduceBlocks(c, a.Len(), workers, func(m *float64, lo, hi int) {
		for i := lo; i < hi; i++ {
			av, bv, rv, tv := float64(ad[ao+i*as]), float64(bd[bo+i*bs]), float64(rd[ro+i*rs]), float64(td[to+i*ts])
			if !finite64(av) || !finite64(bv) || !finite64(rv) || !finite64(tv) || tv < 0 {
				*m = math.Inf(1)
				return
			}
			scale := tv + rtol*max(math.Abs(av), math.Abs(bv))
			if math.IsInf(scale, 1) {
				scale = math.MaxFloat64
			}
			q := math.Abs(rv) / scale
			if !finite64(q) {
				*m = math.Inf(1)
				return
			}
			*m = max(*m, q)
		}
	}, func(m *float64, b float64) { *m = max(*m, b) })
}
func registerWeighted[T float32 | float64](r *dispatch.Registry, o reduction.Core[T], workers int) error {
	key := numericKey[T](descriptor.Strided)
	f := reduction.WeightedErrorKernel[T](func(c context.Context, _ compute.KernelContext, a, b, res, atol view.Vector[T], rtol float64) (float64, error) {
		return weightedError(c, a, b, res, atol, rtol, workers)
	})
	if err := register(r, o.WeightedErrorOp, key, f); err != nil {
		return err
	}
	g := reduction.WeightedErrorIntoKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[float64], a, b, res, atol view.Vector[T], rtol float64) error {
		v, err := weightedError(c, a, b, res, atol, rtol, workers)
		if err != nil {
			return err
		}
		d.Set(0, v)
		return nil
	})
	return registerPair(r, key, o.WeightedErrorIntoOp, o.WeightedErrorAsyncOp, g)
}
