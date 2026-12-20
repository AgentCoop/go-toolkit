package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/convert"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/random"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/scan"
	"go-toolkit/compute/ops/sorting"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/ops/tensor"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

func numericKey[T view.Scalar](layout descriptor.Layout) dispatch.Key {
	return dispatch.Key{Device: device.KindCPU, DType: view.DTypeOf[T](), Layout: layout}
}
func registerPair[F any](r *dispatch.Registry, key dispatch.Key, op, async dispatch.Operation[F], fn F) error {
	if err := register(r, op, key, fn); err != nil {
		return err
	}
	return register(r, async, key, fn)
}
func registerMath[T elementwise.Real](r *dispatch.Registry, o elementwise.Operations[T], workers int) error {
	key := numericKey[T](descriptor.Strided)
	for _, item := range []struct {
		op, async dispatch.Operation[elementwise.Kernel[T]]
		fn        func(float64, float64, float64) float64
	}{
		{o.AbsOp, o.AbsAsyncOp, func(x, a, b float64) float64 { return math.Abs(x) }},
		{o.SqrtOp, o.SqrtAsyncOp, func(x, a, b float64) float64 { return math.Sqrt(x) }},
		{o.ExpOp, o.ExpAsyncOp, func(x, a, b float64) float64 { return math.Exp(x) }},
		{o.LogOp, o.LogAsyncOp, func(x, a, b float64) float64 { return math.Log(x) }},
		{o.ReciprocalOp, o.ReciprocalAsyncOp, func(x, a, b float64) float64 { return 1 / x }},
		{o.PowOp, o.PowAsyncOp, func(x, a, b float64) float64 { return math.Pow(x, a) }},
		{o.ClampOp, o.ClampAsyncOp, func(x, a, b float64) float64 {
			if x < a {
				return a
			}
			if x > b {
				return b
			}
			return x
		}},
	} {
		f := elementwise.Kernel[T](func(c context.Context, _ compute.KernelContext, d, x view.Vector[T], a, b T) error {
			ds, do := d.HostStorage()
			xs, xo := x.HostStorage()
			di, xi := d.Stride(), x.Stride()
			return elementwiseBlocks(c, d.Len(), workers, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					ds[do+i*di] = T(item.fn(float64(xs[xo+i*xi]), float64(a), float64(b)))
				}
			})
		})
		if err := registerPair(r, key, item.op, item.async, f); err != nil {
			return err
		}
	}
	return nil
}
func registerConvert[D, S vector.Number](r *dispatch.Registry, o convert.Operations[D, S], workers int, cast func(S) D) error {
	f := convert.Kernel[D, S](func(c context.Context, _ compute.KernelContext, d view.Vector[D], x view.Vector[S]) error {
		ds, do := d.HostStorage()
		xs, xo := x.HostStorage()
		di, xi := d.Stride(), x.Stride()
		return elementwiseBlocks(c, d.Len(), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				ds[do+i*di] = cast(xs[xo+i*xi])
			}
		})
	})
	return registerPair(r, numericKey[D](descriptor.Strided), o.Op, o.AsyncOp, f)
}
func mix64(x uint64) uint64 {
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

const rngStep uint64 = 0x9e3779b97f4a7c15

func registerRandom[T elementwise.Real](r *dispatch.Registry, o random.Operations[T], workers int) error {
	key := numericKey[T](descriptor.Strided)
	f32 := view.DTypeOf[T]() == descriptor.Float32
	for _, item := range []struct {
		op, async dispatch.Operation[random.Kernel[T]]
		normal    bool
	}{
		{o.UniformOp, o.UniformAsyncOp, false}, {o.NormalOp, o.NormalAsyncOp, true},
	} {
		fn := random.Kernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[T], seed uint64) error {
			xs, off := d.HostStorage()
			stride := d.Stride()
			return elementwiseBlocks(c, d.Len(), workers, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					if item.normal {
						a := mix64(seed + rngStep*(2*uint64(i)+1))
						b := mix64(seed + rngStep*(2*uint64(i)+2))
						u := (float64(a>>11) + 1) * 0x1p-53
						v := float64(b>>11) * 0x1p-53
						xs[off+i*stride] = T(math.Sqrt(-2*math.Log(u)) * math.Cos(2*math.Pi*v))
					} else {
						a := mix64(seed + rngStep*(uint64(i)+1))
						if f32 {
							xs[off+i*stride] = T(float64(a>>40) * 0x1p-24)
						} else {
							xs[off+i*stride] = T(float64(a>>11) * 0x1p-53)
						}
					}
				}
			})
		})
		if err := registerPair(r, key, item.op, item.async, fn); err != nil {
			return err
		}
	}
	return nil
}
func registerIndexed[T vector.Number](r *dispatch.Registry, o vector.Operations[T], workers int) error {
	key := numericKey[T](descriptor.Strided)
	for _, item := range []struct {
		op      dispatch.Operation[vector.IndexedKernel[T]]
		scatter bool
	}{{o.GatherOp, false}, {o.ScatterOp, true}} {
		fn := vector.IndexedKernel[T](func(c context.Context, _ compute.KernelContext, d, x view.Vector[T], idx view.Vector[int32]) error {
			limit := x.Len()
			if item.scatter {
				limit = d.Len()
			}
			for i := 0; i < idx.Len(); i++ {
				if i%vectorChunk == 0 {
					if err := c.Err(); err != nil {
						return err
					}
				}
				j := int(idx.At(i))
				if j < 0 || j >= limit {
					return vector.ErrIndex
				}
			}
			if item.scatter {
				return blocks(c, idx.Len(), func(lo, hi int) {
					for i := lo; i < hi; i++ {
						d.Set(int(idx.At(i)), x.At(i))
					}
				})
			}
			return elementwiseBlocks(c, idx.Len(), workers, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					d.Set(i, x.At(int(idx.At(i))))
				}
			})
		})
		if err := register(r, item.op, key, fn); err != nil {
			return err
		}
	}
	normal := vector.NormalizeKernel[T](func(c context.Context, _ compute.KernelContext, x view.Vector[T]) error {
		state, err := reduceBlocks(c, x.Len(), workers, func(s *scaledSquares, lo, hi int) {
			for i := lo; i < hi; i++ {
				addComponents(s, x.At(i))
			}
		}, func(a *scaledSquares, b scaledSquares) { a.merge(b) })
		if err != nil {
			return err
		}
		if state.scale == 0 && !state.nan && !state.infinite {
			return nil
		}
		scale, root := state.scale, math.Sqrt(state.squares)
		if state.nan {
			scale, root = math.NaN(), 1
		} else if state.infinite {
			scale, root = math.Inf(1), 1
		}
		return elementwiseBlocks(c, x.Len(), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				div := func(v float64) float64 { return (v / scale) / root }
				var out any
				switch a := any(x.At(i)).(type) {
				case float32:
					out = float32(div(float64(a)))
				case float64:
					out = div(a)
				case complex64:
					out = complex(float32(div(float64(real(a)))), float32(div(float64(imag(a)))))
				case complex128:
					out = complex(div(real(a)), div(imag(a)))
				}
				x.Set(i, out.(T))
			}
		})
	})
	return registerPair(r, key, o.NormalizeOp, o.NormalizeAsyncOp, normal)
}
func registerPairReduction[T vector.Number](r *dispatch.Registry, o reduction.Operations[T], workers int) error {
	f := reduction.DotPairKernel[T](func(c context.Context, _ compute.KernelContext, d, x, y, z view.Vector[T]) error {
		type pair struct{ a, b T }
		p, err := reduceBlocks(c, x.Len(), workers, func(s *pair, lo, hi int) {
			for i := lo; i < hi; i++ {
				v := x.At(i)
				s.a += v * y.At(i)
				s.b += v * z.At(i)
			}
		}, func(a *pair, b pair) { a.a += b.a; a.b += b.b })
		if err != nil {
			return err
		}
		d.Set(0, p.a)
		d.Set(1, p.b)
		return nil
	})
	return registerPair(r, numericKey[T](descriptor.Strided), o.DotPairOp, o.DotPairAsyncOp, f)
}
func registerSparseExtra[T vector.Number](r *dispatch.Registry, o sparse.Operations[T], workers int) error {
	key := numericKey[T](descriptor.CSR)
	diagonal := sparse.DiagonalKernel[T](func(c context.Context, _ compute.KernelContext, d view.Vector[T], a sparse.CSRMatrix[T]) error {
		v := a.ValuesView()
		return elementwiseBlocks(c, d.Len(), workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				var val T
				start, end := a.HostRow(i)
				for j := start; j < end; j++ {
					if a.HostColumn(j) == i {
						val = v.At(j)
						break
					}
				}
				d.Set(i, val)
			}
		})
	})
	if err := registerPair(r, key, o.DiagonalOp, o.DiagonalAsyncOp, diagonal); err != nil {
		return err
	}
	solve := sparse.SolveKernel[T](func(c context.Context, _ compute.KernelContext, x view.Vector[T], a sparse.CSRMatrix[T], tri linalg.Triangle, unit bool) error {
		v := a.ValuesView()
		n := a.Rows()
		if !unit {
			for i := 0; i < n; i++ {
				if err := c.Err(); err != nil {
					return err
				}
				var diag T
				start, end := a.HostRow(i)
				for j := start; j < end; j++ {
					if a.HostColumn(j) == i {
						diag = v.At(j)
						break
					}
				}
				if diag == 0 {
					return linalg.ErrSingular
				}
			}
		}
		for step := 0; step < n; step++ {
			if err := c.Err(); err != nil {
				return err
			}
			i := step
			if tri == linalg.Upper {
				i = n - 1 - step
			}
			sum := x.At(i)
			var diag T = 1
			start, end := a.HostRow(i)
			for j := start; j < end; j++ {
				col := a.HostColumn(j)
				if col == i && !unit {
					diag = v.At(j)
				} else if tri == linalg.Lower && col < i || tri == linalg.Upper && col > i {
					sum -= v.At(j) * x.At(col)
				}
			}
			x.Set(i, sum/diag)
		}
		return nil
	})
	return register(r, o.TRSVOp, key, solve)
}
func registerNumeric(r *dispatch.Registry, w int) error {
	if err := registerTensor(r, tensor.Float32(), w); err != nil {
		return err
	}
	if err := registerTensor(r, tensor.Float64(), w); err != nil {
		return err
	}
	for _, fn := range []func() error{
		func() error { return registerMask(r, w) },
		func() error { return registerFinite(r, reduction.Float32().Core) },
		func() error { return registerFinite(r, reduction.Float64().Core) },
		func() error { return registerFinite(r, reduction.Complex64().Core) },
		func() error { return registerFinite(r, reduction.Complex128().Core) },
		func() error { return registerWeighted(r, reduction.Float32().Core, w) },
		func() error { return registerWeighted(r, reduction.Float64().Core, w) },
		func() error { return registerScan(r, scan.Uint32()) },
		func() error { return registerScan(r, scan.Uint64()) },
		func() error { return registerCoreReduction(r, reduction.Float32().Core) },
		func() error { return registerCoreReduction(r, reduction.Float64().Core) },
		func() error { return registerCoreReduction(r, reduction.Complex64().Core) },
		func() error { return registerCoreReduction(r, reduction.Complex128().Core) },
		func() error { return registerScan(r, scan.Float32()) },
		func() error { return registerScan(r, scan.Float64()) },
		func() error { return registerScan(r, scan.Complex64()) },
		func() error { return registerScan(r, scan.Complex128()) },
		func() error { return registerScan(r, scan.Int32()) },
		func() error { return registerScan(r, scan.Int64()) },
		func() error { return registerSorting(r, sorting.Float32()) },
		func() error { return registerSorting(r, sorting.Float64()) },
		func() error { return registerSorting(r, sorting.Int32()) },
		func() error { return registerSorting(r, sorting.Int64()) },
		func() error { return registerSorting(r, sorting.Uint32()) },
		func() error { return registerSorting(r, sorting.Uint64()) },
		func() error { return registerBasicElementwise(r, elementwise.Float32().BasicOperations, w) },
		func() error { return registerExtendedReal(r, elementwise.Float32().ExtendedReal, w) },
		func() error { return registerBasicElementwise(r, elementwise.Float64().BasicOperations, w) },
		func() error { return registerExtendedReal(r, elementwise.Float64().ExtendedReal, w) },
		func() error { return registerBasicElementwise(r, elementwise.Complex64(), w) },
		func() error { return registerBasicElementwise(r, elementwise.Complex128(), w) },
		func() error { return registerMath(r, elementwise.Float32(), w) }, func() error { return registerMath(r, elementwise.Float64(), w) },
		func() error {
			return registerConvert(r, convert.Float32ToFloat64(), w, func(x float32) float64 { return float64(x) })
		},
		func() error {
			return registerConvert(r, convert.Float64ToFloat32(), w, func(x float64) float32 { return float32(x) })
		},
		func() error {
			return registerConvert(r, convert.Complex64ToComplex128(), w, func(x complex64) complex128 { return complex128(x) })
		},
		func() error {
			return registerConvert(r, convert.Complex128ToComplex64(), w, func(x complex128) complex64 { return complex64(x) })
		},
		func() error { return registerRandom(r, random.Float32(), w) }, func() error { return registerRandom(r, random.Float64(), w) },
		func() error { return registerIndexed(r, vector.Float32(), w) }, func() error { return registerIndexed(r, vector.Float64(), w) },
		func() error { return registerIndexed(r, vector.Complex64(), w) }, func() error { return registerIndexed(r, vector.Complex128(), w) },
		func() error { return registerPairReduction(r, reduction.Float32(), w) }, func() error { return registerPairReduction(r, reduction.Float64(), w) },
		func() error { return registerPairReduction(r, reduction.Complex64(), w) }, func() error { return registerPairReduction(r, reduction.Complex128(), w) },
		func() error { return registerSparseExtra(r, sparse.Float32(), w) }, func() error { return registerSparseExtra(r, sparse.Float64(), w) },
		func() error { return registerSparseExtra(r, sparse.Complex64(), w) }, func() error { return registerSparseExtra(r, sparse.Complex128(), w) },
	} {
		if err := fn(); err != nil {
			return err
		}
	}
	return nil
}
