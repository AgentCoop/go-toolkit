package cpu

import (
	"context"

	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// gemmBlocked accumulates adjacent columns together to reuse A and access B
// in row order. Each worker owns a disjoint logical output interval, including
// on signed-stride views. Each output retains the original contraction order.
func gemmBlocked[T vector.Number](ctx context.Context, c, a, b view.Matrix[T], alpha, beta T, p linalg.Level3Params, workers int) error {
	cd, co := c.HostStorage()
	ad, ao := a.HostStorage()
	bd, bo := b.HostStorage()
	cr, cc, ar, ac, br, bc := c.RowStride(), c.ColStride(), a.RowStride(), a.ColStride(), b.RowStride(), b.ColStride()
	cols, inner := c.Cols(), a.Cols()
	return elementwiseBlocks(ctx, c.NumElements(), workers, func(lo, hi int) {
		for z := lo; z < hi; {
			i, j := z/cols, z%cols
			count := min(16, cols-j, hi-z)
			var sums [16]T
			if alpha != 0 && inner != 0 {
				for k := 0; k < inner; k++ {
					av := ad[ao+i*ar+k*ac]
					if p.ConjugateA {
						av = conjugate(av)
					}
					base := bo + k*br + j*bc
					for t := 0; t < count; t++ {
						bv := bd[base+t*bc]
						if p.ConjugateB {
							bv = conjugate(bv)
						}
						sums[t] += av * bv
					}
				}
			}
			for t := 0; t < count; t++ {
				var v T
				if alpha != 0 && inner != 0 {
					v = alpha * sums[t]
				}
				idx := co + i*cr + (j+t)*cc
				if beta != 0 {
					v += beta * cd[idx]
				}
				cd[idx] = v
			}
			z += count
		}
	})
}
