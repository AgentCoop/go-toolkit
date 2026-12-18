package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

type orderedReal interface{ float32 | float64 }
type extremeState[T orderedReal] struct {
	value T
	index int
	valid bool
}

func registerExtrema[T orderedReal](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, workers int) error {
	makeKernel := func(maximum bool) vector.ExtremaKernel[T] {
		return func(c context.Context, _ compute.KernelContext, x view.Vector[T]) (T, int, error) {
			d, off := x.HostStorage()
			stride := x.Stride()
			merge := func(a *extremeState[T], b extremeState[T]) {
				if !b.valid {
					return
				}
				an, bn := math.IsNaN(float64(a.value)), math.IsNaN(float64(b.value))
				if !a.valid || bn && !an || bn == an && (bn && b.index < a.index || !bn && (b.value == a.value && b.index < a.index || maximum && b.value > a.value || !maximum && b.value < a.value)) {
					*a = b
				}
			}
			s, err := reduceBlocks(c, x.Len(), workers, func(a *extremeState[T], lo, hi int) {
				for i := lo; i < hi; i++ {
					merge(a, extremeState[T]{d[off+i*stride], i, true})
				}
			}, merge)
			return s.value, s.index, err
		}
	}
	if err := register(r, o.MinOp, key, makeKernel(false)); err != nil {
		return err
	}
	return register(r, o.MaxOp, key, makeKernel(true))
}
