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

func reductionDivisor[T vector.Number](n int) T {
	switch any(*new(T)).(type) {
	case float32:
		return any(float32(n)).(T)
	case float64:
		return any(float64(n)).(T)
	case complex64:
		return any(complex(float32(n), float32(0))).(T)
	default:
		return any(complex(float64(n), 0)).(T)
	}
}
func reduceValue[T vector.Number](c context.Context, d, x view.Vector[T], op reduction.ValueKind) error {
	var sum T
	if op == reduction.ProductKind {
		sum = 1
	}
	for i := 0; i < x.Len(); i++ {
		if i%vectorChunk == 0 {
			if err := c.Err(); err != nil {
				return err
			}
		}
		v := x.At(i)
		if op == reduction.ProductKind {
			sum *= v
		} else if op == reduction.MeanKind {
			sum += v / reductionDivisor[T](x.Len())
		} else {
			sum += v
		}
	}
	d.Set(0, sum)
	return c.Err()
}
func reduceStat[T vector.Number](c context.Context, d view.Vector[float64], x view.Vector[T], op reduction.StatKind, ddof int) error {
	var a, b, m2, scale, ssq float64
	if op == reduction.LogSumExpKind {
		peak := math.Inf(-1)
		for i := 0; i < x.Len(); i++ {
			if i%vectorChunk == 0 {
				if err := c.Err(); err != nil {
					return err
				}
			}
			v, _ := ewParts(x.At(i))
			if math.IsNaN(v) {
				d.Set(0, math.NaN())
				return nil
			}
			peak = math.Max(peak, v)
		}
		if math.IsInf(peak, 0) {
			d.Set(0, peak)
			return nil
		}
		for i := 0; i < x.Len(); i++ {
			if i%vectorChunk == 0 {
				if err := c.Err(); err != nil {
					return err
				}
			}
			v, _ := ewParts(x.At(i))
			m2 += math.Exp(v - peak)
		}
		d.Set(0, peak+math.Log(m2))
		return c.Err()
	}
	for i := 0; i < x.Len(); i++ {
		if i%vectorChunk == 0 {
			if err := c.Err(); err != nil {
				return err
			}
		}
		r, j := ewParts(x.At(i))
		if op == reduction.VarianceKind || op == reduction.StdDevKind {
			if math.IsInf(r, 0) || math.IsInf(j, 0) || math.IsNaN(r) || math.IsNaN(j) {
				d.Set(0, math.NaN())
				return nil
			}
			deltaR, deltaI := r-a, j-b
			a += deltaR / float64(i+1)
			b += deltaI / float64(i+1)
			m2 += deltaR*(r-a) + deltaI*(j-b)
		} else {
			for _, v := range []float64{math.Abs(r), math.Abs(j)} {
				if math.IsNaN(v) {
					scale = math.NaN()
					continue
				}
				if math.IsNaN(scale) {
					continue
				}
				if math.IsInf(v, 0) {
					scale = math.Inf(1)
					ssq = 1
					continue
				}
				if math.IsInf(scale, 0) || v == 0 {
					continue
				}
				if v > scale {
					q := scale / v
					ssq = 1 + ssq*q*q
					scale = v
				} else {
					q := v / scale
					ssq += q * q
				}
			}
		}
	}
	var out float64
	switch op {
	case reduction.VarianceKind:
		out = math.Max(0, m2/float64(x.Len()-ddof))
	case reduction.StdDevKind:
		out = math.Sqrt(math.Max(0, m2/float64(x.Len()-ddof)))
	case reduction.RMSKind:
		out = scale * math.Sqrt(ssq/float64(x.Len()))
	case reduction.SumSquaresKind:
		out = scale * (scale * ssq)
	}
	d.Set(0, out)
	return c.Err()
}
func registerCoreReduction[T vector.Number](r *dispatch.Registry, o reduction.Core[T]) error {
	key := numericKey[T](descriptor.Strided)
	v := reduction.ValueKernel[T](func(c context.Context, _ compute.KernelContext, d, x view.Vector[T], op reduction.ValueKind) error {
		return reduceValue(c, d, x, op)
	})
	for _, p := range []struct {
		op, async dispatch.Operation[reduction.ValueKernel[T]]
	}{{o.SumOp.Sync, o.SumOp.Async}, {o.ProductOp.Sync, o.ProductOp.Async}, {o.MeanOp.Sync, o.MeanOp.Async}} {
		if err := registerPair(r, key, p.op, p.async, v); err != nil {
			return err
		}
	}
	stat := reduction.StatKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[float64], x view.Vector[T], op reduction.StatKind, ddof int) error {
		return reduceStat(c, d, x, op, ddof)
	})
	if err := registerPair(r, key, o.StatOp.Sync, o.StatOp.Async, stat); err != nil {
		return err
	}
	cnt := reduction.CountKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[int64], x view.Vector[T], op reduction.CountKind) error {
		var sum int64
		for i := 0; i < x.Len(); i++ {
			if i%vectorChunk == 0 {
				if err := c.Err(); err != nil {
					return err
				}
			}
			if x.At(i) != 0 {
				sum++
			}
		}
		if op == reduction.AllKind {
			if sum == int64(x.Len()) {
				sum = 1
			} else {
				sum = 0
			}
		} else if op == reduction.AnyKind && sum != 0 {
			sum = 1
		}
		d.Set(0, sum)
		return c.Err()
	})
	if err := registerPair(r, key, o.CountOp.Sync, o.CountOp.Async, cnt); err != nil {
		return err
	}
	ext := reduction.ExtremaKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[T], idx view.Vector[int64], x view.Vector[T], maximum bool) error {
		best := x.At(0)
		bv, _ := ewParts(best)
		iBest := 0
		for i := 1; i < x.Len(); i++ {
			if i%vectorChunk == 0 {
				if err := c.Err(); err != nil {
					return err
				}
			}
			v := x.At(i)
			a, _ := ewParts(v)
			if !math.IsNaN(bv) && (math.IsNaN(a) || maximum && a > bv || !maximum && a < bv) {
				best, bv, iBest = v, a, i
			}
		}
		d.Set(0, best)
		idx.Set(0, int64(iBest))
		return c.Err()
	})
	return registerPair(r, key, o.ExtremaOp.Sync, o.ExtremaOp.Async, ext)
}
