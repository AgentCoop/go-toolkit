package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"sync/atomic"
)

func registerCombination[T vector.Number](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, workers int) error {
	f := vector.CombinationKernel[T](func(ctx context.Context, _ compute.KernelContext, d view.Vector[T], xs []view.Vector[T], cs []T) error {
		return combination(ctx, d, xs, cs, workers, nil)
	})
	if err := registerPair(r, key, o.LinearCombinationOp, o.LinearCombinationAsyncOp, f); err != nil {
		return err
	}
	g := vector.CheckedCombinationKernel[T](func(ctx context.Context, _ compute.KernelContext, valid view.Vector[int64], d view.Vector[T], xs []view.Vector[T], cs []T) error {
		return combination(ctx, d, xs, cs, workers, &valid)
	})
	return register(r, o.LinearCombinationCheckedAsyncOp, key, g)
}

func combination[T vector.Number](ctx context.Context, d view.Vector[T], xs []view.Vector[T], cs []T, workers int, valid *view.Vector[int64]) error {
	dd, off := d.HostStorage()
	var data [vector.MaxCombinationTerms][]T
	var offsets, strides [vector.MaxCombinationTerms]int
	var coeffs [vector.MaxCombinationTerms]T
	count := 0
	contiguous := d.Stride() == 1
	for i, x := range xs {
		if cs[i] == 0 {
			continue
		}
		data[count], offsets[count] = x.HostStorage()
		strides[count] = x.Stride()
		contiguous = contiguous && strides[count] == 1
		coeffs[count] = cs[i]
		count++
	}
	var invalid atomic.Bool
	ds := d.Stride()
	err := elementwiseBlocks(ctx, d.Len(), workers, func(lo, hi int) {
		if contiguous {
			var inputs [vector.MaxCombinationTerms][]T
			for j := 0; j < count; j++ {
				inputs[j] = data[j][offsets[j]+lo : offsets[j]+hi]
			}
			out := dd[off+lo : off+hi]
			combinationContiguous(out, inputs, coeffs, count)
			if valid != nil {
				for _, q := range out {
					if !combinationFinite(q) {
						invalid.Store(true)
						break
					}
				}
			}
			return
		}
		bad := false
		for i := lo; i < hi; i++ {
			var total T
			for j := 0; j < count; j++ {
				total += coeffs[j] * data[j][offsets[j]+i*strides[j]]
			}
			dd[off+i*ds] = total
			if valid != nil && !combinationFinite(total) {
				bad = true
			}
		}
		if bad {
			invalid.Store(true)
		}
	})
	if err == nil && valid != nil && invalid.Load() {
		valid.Set(0, 0)
	}
	return err
}
func combinationFinite[T vector.Number](v T) bool {
	switch x := any(v).(type) {
	case float64:
		return finite64(x)
	case float32:
		return finite32(x)
	case complex64:
		return finite32(real(x)) && finite32(imag(x))
	case complex128:
		return finite64(real(x)) && finite64(imag(x))
	}
	return false
}

// Fixed-arity contiguous loops avoid nested dynamic indexing. Preserve the
// zero-initialized term order and exact-alias semantics of the generic path.
func combinationContiguous[T vector.Number](out []T, x [vector.MaxCombinationTerms][]T, c [vector.MaxCombinationTerms]T, count int) {
	var zero T
	switch count {
	case 0:
		clear(out)
	case 1:
		for i := range out {
			out[i] = zero + c[0]*x[0][i]
		}
	case 2:
		for i := range out {
			out[i] = zero + c[0]*x[0][i] + c[1]*x[1][i]
		}
	case 3:
		for i := range out {
			out[i] = zero + c[0]*x[0][i] + c[1]*x[1][i] + c[2]*x[2][i]
		}
	case 4:
		for i := range out {
			out[i] = zero + c[0]*x[0][i] + c[1]*x[1][i] + c[2]*x[2][i] + c[3]*x[3][i]
		}
	case 5:
		for i := range out {
			out[i] = zero + c[0]*x[0][i] + c[1]*x[1][i] + c[2]*x[2][i] + c[3]*x[3][i] + c[4]*x[4][i]
		}
	case 6:
		for i := range out {
			out[i] = zero + c[0]*x[0][i] + c[1]*x[1][i] + c[2]*x[2][i] + c[3]*x[3][i] + c[4]*x[4][i] + c[5]*x[5][i]
		}
	case 7:
		for i := range out {
			out[i] = zero + c[0]*x[0][i] + c[1]*x[1][i] + c[2]*x[2][i] + c[3]*x[3][i] + c[4]*x[4][i] + c[5]*x[5][i] + c[6]*x[6][i]
		}
	case 8:
		for i := range out {
			out[i] = zero + c[0]*x[0][i] + c[1]*x[1][i] + c[2]*x[2][i] + c[3]*x[3][i] + c[4]*x[4][i] + c[5]*x[5][i] + c[6]*x[6][i] + c[7]*x[7][i]
		}
	}
}
