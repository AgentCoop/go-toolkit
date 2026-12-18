package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu/features"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

const avx2Feature device.Feature = "cpu.avx2"
const avx512Feature device.Feature = "cpu.avx512f"

func simdCandidate[F any](fn F, wide bool) dispatch.Candidate[F] {
	id, feature, priority, minLen := "go-avx2", avx2Feature, 10, 32
	if wide {
		id, feature, priority, minLen = "go-avx512", avx512Feature, 20, 64
	}
	return dispatch.Candidate[F]{ID: id, Driver: driver, Requires: []device.Feature{feature}, Priority: priority, Deterministic: true, Kernel: fn,
		SupportsVector: func(ops []dispatch.VectorOperand) bool {
			for _, d := range ops {
				if d.Length < minLen || d.Stride != 1 {
					return false
				}
			}
			return true
		},
	}
}
func registerSIMD[T vector.Number](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, workers int) error {
	if !features.AVX2() {
		return nil
	}
	if err := registerSIMDVariant(r, o, key, workers, false); err != nil {
		return err
	}
	if features.AVX512() {
		return registerSIMDVariant(r, o, key, workers, true)
	}
	return nil
}
func registerSIMDVariant[T vector.Number](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, workers int, wide bool) error {
	var z T
	switch any(z).(type) {
	case float32, float64:
	default:
		return nil
	}
	ax := vector.AXPYKernel[T](func(c context.Context, _ compute.KernelContext, y, x view.Vector[T], alpha T) error {
		yd, yo := y.HostStorage()
		xd, xo := x.HostStorage()
		return elementwiseBlocks(c, y.Len(), workers, func(lo, hi int) {
			yy, xx := yd[yo+lo:yo+hi], xd[xo+lo:xo+hi]
			switch d := any(yy).(type) {
			case []float32:
				s, a := any(xx).([]float32), any(alpha).(float32)
				n := len(d) / 8 * 8
				if wide {
					n = len(d) / 16 * 16
					if n > 0 {
						axpy32AVX512(d[:n], s[:n], a)
					}
				} else if n > 0 {
					axpy32AVX2(d[:n], s[:n], a)
				}
				for i := n; i < len(d); i++ {
					d[i] += a * s[i]
				}
			case []float64:
				s, a := any(xx).([]float64), any(alpha).(float64)
				n := len(d) / 4 * 4
				if wide {
					n = len(d) / 8 * 8
					if n > 0 {
						axpy64AVX512(d[:n], s[:n], a)
					}
				} else if n > 0 {
					axpy64AVX2(d[:n], s[:n], a)
				}
				for i := n; i < len(d); i++ {
					d[i] += a * s[i]
				}
			}
		})
	})
	for _, op := range []dispatch.Operation[vector.AXPYKernel[T]]{o.AXPYOp, o.AXPYAsyncOp} {
		if err := dispatch.Register(r, op, key, simdCandidate(ax, wide)); err != nil {
			return err
		}
	}
	sc := vector.ScaleKernel[T](func(c context.Context, _ compute.KernelContext, x view.Vector[T], alpha T) error {
		xd, xo := x.HostStorage()
		return elementwiseBlocks(c, x.Len(), workers, func(lo, hi int) {
			switch d := any(xd[xo+lo : xo+hi]).(type) {
			case []float32:
				a := any(alpha).(float32)
				n := len(d) / 8 * 8
				if wide {
					n = len(d) / 16 * 16
					if n > 0 {
						scale32AVX512(d[:n], a)
					}
				} else if n > 0 {
					scale32AVX2(d[:n], a)
				}
				for i := n; i < len(d); i++ {
					d[i] *= a
				}
			case []float64:
				a := any(alpha).(float64)
				n := len(d) / 4 * 4
				if wide {
					n = len(d) / 8 * 8
					if n > 0 {
						scale64AVX512(d[:n], a)
					}
				} else if n > 0 {
					scale64AVX2(d[:n], a)
				}
				for i := n; i < len(d); i++ {
					d[i] *= a
				}
			}
		})
	})
	for _, op := range []dispatch.Operation[vector.ScaleKernel[T]]{o.ScaleOp, o.ScaleAsyncOp} {
		if err := dispatch.Register(r, op, key, simdCandidate(sc, wide)); err != nil {
			return err
		}
	}
	return nil
}
