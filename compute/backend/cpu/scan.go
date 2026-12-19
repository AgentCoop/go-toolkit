package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/scan"
	"go-toolkit/compute/view"
	"math"
)

func scanIdentity[T scan.Number](kind scan.Kind) T {
	if kind == scan.Sum {
		return 0
	}
	if kind == scan.Product {
		return 1
	}
	sign := 1
	if kind == scan.Max {
		sign = -1
	}
	switch any(*new(T)).(type) {
	case float32:
		return any(float32(math.Inf(sign))).(T)
	case float64:
		return any(math.Inf(sign)).(T)
	case uint32:
		if sign == 1 {
			return any(uint32(math.MaxUint32)).(T)
		}
		return 0
	case uint64:
		if sign == 1 {
			return any(uint64(math.MaxUint64)).(T)
		}
		return 0
	case int32:
		if sign == 1 {
			return any(int32(math.MaxInt32)).(T)
		}
		return any(int32(math.MinInt32)).(T)
	case int64:
		if sign == 1 {
			return any(int64(math.MaxInt64)).(T)
		}
		return any(int64(math.MinInt64)).(T)
	}
	return 0
}
func scanCombine[T scan.Number](a, b T, kind scan.Kind) T {
	if kind == scan.Sum {
		return a + b
	}
	if kind == scan.Product {
		return a * b
	}
	maximum := kind == scan.Max
	switch x := any(a).(type) {
	case float32:
		y := any(b).(float32)
		if math.IsNaN(float64(x)) {
			return a
		}
		if math.IsNaN(float64(y)) {
			return b
		}
		if maximum {
			return any(max(x, y)).(T)
		}
		return any(min(x, y)).(T)
	case float64:
		y := any(b).(float64)
		if math.IsNaN(x) {
			return a
		}
		if math.IsNaN(y) {
			return b
		}
		if maximum {
			return any(max(x, y)).(T)
		}
		return any(min(x, y)).(T)
	case uint32:
		y := any(b).(uint32)
		if maximum {
			return any(max(x, y)).(T)
		}
		return any(min(x, y)).(T)
	case uint64:
		y := any(b).(uint64)
		if maximum {
			return any(max(x, y)).(T)
		}
		return any(min(x, y)).(T)
	case int32:
		y := any(b).(int32)
		if maximum {
			return any(max(x, y)).(T)
		}
		return any(min(x, y)).(T)
	case int64:
		y := any(b).(int64)
		if maximum {
			return any(max(x, y)).(T)
		}
		return any(min(x, y)).(T)
	}
	return a
}
func registerScan[T scan.Number](r *dispatch.Registry, o scan.Operations[T]) error {
	f := scan.Kernel[T](func(c context.Context, _ compute.KernelContext, d, x view.Vector[T], heads view.Vector[int32], seg bool, opts scan.Options) error {
		id := scanIdentity[T](opts.Kind)
		acc := id
		for i := 0; i < x.Len(); i++ {
			if i%vectorChunk == 0 {
				if err := c.Err(); err != nil {
					return err
				}
			}
			v := x.At(i)
			if seg && heads.At(i) != 0 {
				acc = id
			}
			if opts.Mode == scan.Exclusive {
				d.Set(i, acc)
			}
			acc = scanCombine(acc, v, opts.Kind)
			if opts.Mode == scan.Inclusive {
				d.Set(i, acc)
			}
		}
		return c.Err()
	})
	return registerPair(r, numericKey[T](descriptor.Strided), o.Op.Sync, o.Op.Async, f)
}
