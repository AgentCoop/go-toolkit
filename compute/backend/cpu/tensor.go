package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/tensor"
	"go-toolkit/compute/view"
	"math"
	"sync"
)

func registerTensor[T tensor.Real](r *dispatch.Registry, o tensor.Operations[T], workers int) error {
	key := numericKey[T](descriptor.Strided)
	m := tensor.MapKernel[T](func(c context.Context, _ compute.KernelContext, d, x view.Vector[T], idx view.Vector[int32]) error {
		ds, _ := d.ContiguousData()
		xs, _ := x.ContiguousData()
		ids, _ := idx.ContiguousData()
		return elementwiseBlocks(c, len(ds), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				j := int(ids[i])
				if j >= 0 && j < len(xs) {
					ds[i] = xs[j]
				} else {
					ds[i] = 0
				}
			}
		})
	})
	if err := registerPair(r, key, o.MapOp.Sync, o.MapOp.Async, m); err != nil {
		return err
	}
	adj := tensor.AdjointKernel[T](func(c context.Context, _ compute.KernelContext, d, x view.Vector[T], offsets, idx view.Vector[int32]) error {
		ds, _ := d.ContiguousData()
		xs, _ := x.ContiguousData()
		ids, _ := idx.ContiguousData()
		off, _ := offsets.ContiguousData()
		return elementwiseBlocks(c, len(ds), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				v := float64(ds[i])
				a, b := max(0, min(len(ids), int(off[i]))), max(0, min(len(ids), int(off[i+1])))
				for j := a; j < b; j++ {
					k := int(ids[j])
					if k >= 0 && k < len(xs) {
						v += float64(xs[k])
					}
				}
				ds[i] = T(v)
			}
		})
	})
	if err := registerPair(r, key, o.AdjointOp.Sync, o.AdjointOp.Async, adj); err != nil {
		return err
	}
	row := tensor.RowKernel[T](func(c context.Context, _ compute.KernelContext, d, x view.Vector[T], cols int, kind tensor.RowKind, eps T) error {
		ds, _ := d.ContiguousData()
		xs, _ := x.ContiguousData()
		return tensorRowBlocks(c, len(xs)/cols, cols, workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				a := xs[i*cols : (i+1)*cols]
				if kind == tensor.Max {
					j := rowArgmax(a)
					ds[i] = a[j]
					continue
				}
				b := ds[i*cols : (i+1)*cols]
				if kind == tensor.LogSoftmax {
					m := float64(a[rowArgmax(a)])
					var total float64
					for _, v := range a {
						total += math.Exp(float64(v) - m)
					}
					l := math.Log(total)
					for j, v := range a {
						b[j] = T((float64(v) - m) - l)
					}
				} else {
					mean, inv := rowStats(a, kind, float64(eps))
					for j, v := range a {
						b[j] = T((float64(v) - mean) * inv)
					}
				}
			}
		})
	})
	if err := registerPair(r, key, o.RowsOp.Sync, o.RowsOp.Async, row); err != nil {
		return err
	}
	back := tensor.RowBackKernel[T](func(c context.Context, _ compute.KernelContext, d, x, g view.Vector[T], cols int, kind tensor.RowKind, eps T) error {
		ds, _ := d.ContiguousData()
		xs, _ := x.ContiguousData()
		gs, _ := g.ContiguousData()
		return tensorRowBlocks(c, len(xs)/cols, cols, workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				a, b := xs[i*cols:(i+1)*cols], ds[i*cols:(i+1)*cols]
				if kind == tensor.Max {
					clear(b)
					b[rowArgmax(a)] = gs[i]
					continue
				}
				q := gs[i*cols : (i+1)*cols]
				var sg float64
				for _, v := range q {
					sg += float64(v)
				}
				if kind == tensor.LogSoftmax {
					for j, v := range a {
						b[j] = T(float64(q[j]) - math.Exp(float64(v))*sg)
					}
					continue
				}
				mean, inv := rowStats(a, kind, float64(eps))
				var dot float64
				for j, v := range a {
					dot += float64(q[j]) * (float64(v) - mean) * inv
				}
				if kind == tensor.RMSNorm {
					sg = 0
				}
				for j, v := range a {
					z := (float64(v) - mean) * inv
					b[j] = T(inv * (float64(q[j]) - sg/float64(cols) - z*dot/float64(cols)))
				}
			}
		})
	})
	if err := registerPair(r, key, o.RowsBackOp.Sync, o.RowsBackOp.Async, back); err != nil {
		return err
	}
	mask := tensor.MaskKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[T], p T, seed uint64) error {
		ds, _ := d.ContiguousData()
		return elementwiseBlocks(c, len(ds), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				v := float64(mix64(seed+rngStep*(uint64(i)+1))>>11) * 0x1p-53
				if v < float64(p) {
					ds[i] = 0
				} else {
					ds[i] = T(1 / (1 - float64(p)))
				}
			}
		})
	})
	return registerPair(r, key, o.DropoutMaskOp.Sync, o.DropoutMaskOp.Async, mask)
}
func rowArgmax[T tensor.Real](a []T) int {
	j := 0
	if math.IsNaN(float64(a[0])) {
		return 0
	}
	for i := 1; i < len(a); i++ {
		if a[i] > a[j] || math.IsNaN(float64(a[i])) {
			j = i
			if math.IsNaN(float64(a[i])) {
				break
			}
		}
	}
	return j
}
func rowStats[T tensor.Real](a []T, kind tensor.RowKind, eps float64) (float64, float64) {
	var mean float64
	if kind == tensor.LayerNorm {
		for _, v := range a {
			mean += float64(v) / float64(len(a))
		}
	}
	var scale float64
	for _, v := range a {
		scale = max(scale, math.Abs(float64(v)-mean))
	}
	if scale == 0 {
		return mean, 1 / math.Sqrt(eps)
	}
	var squares float64
	for _, v := range a {
		z := (float64(v) - mean) / scale
		squares += z * z
	}
	// hypot avoids squaring large scales and handles tiny scales.
	return mean, 1 / math.Hypot(scale*math.Sqrt(squares/float64(len(a))), math.Sqrt(eps))
}

// Partition independent rows using element count, not just row count.
func tensorRowBlocks(ctx context.Context, rows, cols, limit int, fn func(int, int)) error {
	n := min(rows, workerCount(rows*cols, limit))
	if n < 2 {
		return blocks(ctx, rows, fn)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	var wg sync.WaitGroup
	q, r := rows/n, rows%n
	run := func(i int) {
		lo := i*q + min(i, r)
		hi := (i+1)*q + min(i+1, r)
		for j := lo; j < hi; j++ {
			if ctx.Err() != nil {
				return
			}
			fn(j, j+1)
		}
	}
	for i := 1; i < n; i++ {
		startWorker(&wg, i, run)
	}
	run(0)
	wg.Wait()
	return ctx.Err()
}
