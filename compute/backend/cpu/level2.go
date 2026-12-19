package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// level2At reads only physically stored values and implements logical
// transpose, unit triangular diagonal and Hermitian reflection.
func level2At[T vector.Number](a view.Matrix[T], p linalg.Level2Params, i, j int) (T, bool) {
	if p.Trans != linalg.NoTrans {
		i, j = j, i
	}
	if p.Kind == linalg.Triangular && i == j && p.Diagonal == linalg.Unit {
		return T(1), true
	}
	mirrored := false
	if p.Kind == linalg.Symmetric || p.Kind == linalg.Hermitian {
		if (p.Triangle == linalg.Upper && i > j) || (p.Triangle == linalg.Lower && i < j) {
			i, j = j, i
			mirrored = true
		}
	}
	r, c, ok := p.StoredIndex(i, j)
	if !ok {
		return T(0), false
	}
	v := a.At(r, c)
	if p.Kind == linalg.Hermitian {
		if i == j {
			v = realPart(v)
		} else if mirrored {
			v = conjugate(v)
		}
	}
	if p.Trans == linalg.ConjTrans {
		v = conjugate(v)
	}
	return v, true
}
func registerLevel2[T vector.Number](r *dispatch.Registry, o linalg.Operations[T], key dispatch.Key, workers int) error {
	mv := linalg.Level2Kernel[T](func(ctx context.Context, _ compute.KernelContext, a view.Matrix[T], x, y view.Vector[T], alpha, beta T, p linalg.Level2Params) error {
		return elementwiseBlocks(ctx, y.Len(), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				var sum T
				if alpha != 0 {
					start, end := 0, x.Len()
					if p.Storage == linalg.BandStorage {
						kl, ku := p.KL, p.KU
						if p.Kind != linalg.General {
							kl = p.KL + p.KU
							ku = kl
						}
						if p.Trans != linalg.NoTrans {
							kl, ku = ku, kl
						}
						start = max(0, i-kl)
						end = min(end, i+ku+1)
					}
					for j := start; j < end; j++ {
						if v, ok := level2At(a, p, i, j); ok {
							sum += v * x.At(j)
						}
					}
				}
				var out T
				if alpha != 0 && x.Len() != 0 {
					out = alpha * sum
				}
				if beta != 0 {
					out += beta * y.At(i)
				}
				y.Set(i, out)
			}
		})
	})
	tri := linalg.Level2Kernel[T](func(ctx context.Context, _ compute.KernelContext, a view.Matrix[T], x, _ view.Vector[T], _, _ T, p linalg.Level2Params) error {
		if p.Solve && p.Diagonal == linalg.NonUnit {
			for i := 0; i < x.Len(); i++ {
				if err := ctx.Err(); err != nil {
					return err
				}
				d, _ := level2At(a, p, i, i)
				if d == 0 {
					return linalg.ErrSingular
				}
			}
		}
		upper := p.Triangle == linalg.Upper
		if p.Trans != linalg.NoTrans {
			upper = !upper
		}
		n := x.Len()
		for k := 0; k < n; k++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			i := k
			if upper == p.Solve {
				i = n - 1 - k
			}
			lo, hi := 0, i
			if upper {
				lo, hi = i+1, n
			}
			if p.Storage == linalg.BandStorage {
				b := p.KL + p.KU
				lo = max(lo, i-b)
				hi = min(hi, i+b+1)
			}
			d, _ := level2At(a, p, i, i)
			sum := x.At(i)
			if !p.Solve {
				sum *= d
			}
			for j := lo; j < hi; j++ {
				if v, ok := level2At(a, p, i, j); ok {
					if p.Solve {
						sum -= v * x.At(j)
					} else {
						sum += v * x.At(j)
					}
				}
			}
			if p.Solve && p.Diagonal != linalg.Unit {
				sum /= d
			}
			x.Set(i, sum)
		}
		return nil
	})
	rank := linalg.Level2Kernel[T](func(ctx context.Context, _ compute.KernelContext, a view.Matrix[T], x, y view.Vector[T], alpha, _ T, p linalg.Level2Params) error {
		if alpha == 0 {
			return ctx.Err()
		}
		return elementwiseBlocks(ctx, p.Cols, workers, func(lo, hi int) {
			for j := lo; j < hi; j++ {
				start, end := 0, p.Rows
				if p.Kind != linalg.General {
					if p.Triangle == linalg.Upper {
						end = j + 1
					} else {
						start = j
					}
				}
				for i := start; i < end; i++ {
					ar, ac, ok := p.StoredIndex(i, j)
					if !ok {
						continue
					}
					xv, yv := x.At(i), y.At(j)
					if p.Kind == linalg.Hermitian || p.ConjRank {
						yv = conjugate(yv)
					}
					delta := alpha * xv * yv
					if p.Rank2 {
						if p.Kind == linalg.Hermitian {
							delta += conjugate(alpha) * y.At(i) * conjugate(x.At(j))
						} else {
							delta += alpha * y.At(i) * x.At(j)
						}
					}
					v := a.At(ar, ac) + delta
					if p.Kind == linalg.Hermitian && i == j {
						v = realPart(v)
					}
					a.Set(ar, ac, v)
				}
			}
		})
	})
	for _, p := range []struct {
		op, async dispatch.Operation[linalg.Level2Kernel[T]]
		f         linalg.Level2Kernel[T]
	}{
		{o.MatVecOp, o.MatVecAsyncOp, mv}, {o.TriVecOp, o.TriVecAsyncOp, tri}, {o.RankUpdateOp, o.RankUpdateAsyncOp, rank},
	} {
		if err := register(r, p.op, key, p.f); err != nil {
			return err
		}
		if err := register(r, p.async, key, p.f); err != nil {
			return err
		}
	}
	return nil
}
