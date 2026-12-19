package cpu

import (
	"context"

	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// realPart discards the imaginary component without evaluating its magnitude.
func realPart[T vector.Number](v T) T {
	switch x := any(v).(type) {
	case complex64:
		return any(complex(real(x), float32(0))).(T)
	case complex128:
		return any(complex(real(x), 0)).(T)
	default:
		return v
	}
}

// scaleReal multiplies a real coefficient componentwise, avoiding a spurious
// 0*Inf/NaN contribution from the unused imaginary part of the coefficient.
func scaleReal[T vector.Number](v, coefficient T) T {
	switch x := any(v).(type) {
	case complex64:
		a := real(any(coefficient).(complex64))
		return any(complex(real(x)*a, imag(x)*a)).(T)
	case complex128:
		a := real(any(coefficient).(complex128))
		return any(complex(real(x)*a, imag(x)*a)).(T)
	default:
		return v * coefficient
	}
}
func matrixAt[T vector.Number](a view.Matrix[T], i, j int, conj bool) T {
	v := a.At(i, j)
	if conj {
		return conjugate(v)
	}
	return v
}
func structuredAt[T vector.Number](a view.Matrix[T], i, j int, triangle linalg.Triangle, herm bool) T {
	if i == j && herm {
		return realPart(a.At(i, j))
	}
	if triangle == linalg.Lower && j > i || triangle == linalg.Upper && i > j {
		return matrixAt(a, j, i, herm)
	}
	return a.At(i, j)
}

func registerLevel3[T vector.Number](r *dispatch.Registry, o linalg.Operations[T], key dispatch.Key, workers int) error {
	product := func(structured, herm bool) linalg.Level3Kernel[T] {
		return func(ctx context.Context, _ compute.KernelContext, c, a, b view.Matrix[T], alpha, beta T, p linalg.Level3Params) error {
			inner := a.Cols()
			if structured && p.Side == linalg.Right {
				inner = b.Cols()
			}
			return elementwiseBlocks(ctx, c.NumElements(), workers, func(lo, hi int) {
				for z := lo; z < hi; z++ {
					i, j := z/c.Cols(), z%c.Cols()
					var value T
					if alpha != 0 && inner != 0 {
						var sum T
						for k := 0; k < inner; k++ {
							switch {
							case !structured:
								sum += matrixAt(a, i, k, p.ConjugateA) * matrixAt(b, k, j, p.ConjugateB)
							case p.Side == linalg.Left:
								sum += structuredAt(a, i, k, p.Triangle, herm) * b.At(k, j)
							default:
								sum += b.At(i, k) * structuredAt(a, k, j, p.Triangle, herm)
							}
						}
						value = alpha * sum
					}
					if beta != 0 {
						value += beta * c.At(i, j)
					}
					c.Set(i, j, value)
				}
			})
		}
	}
	rank := func(two, herm bool) linalg.Level3Kernel[T] {
		return func(ctx context.Context, _ compute.KernelContext, c, a, b view.Matrix[T], alpha, beta T, p linalg.Level3Params) error {
			return elementwiseBlocks(ctx, c.NumElements(), workers, func(lo, hi int) {
				for z := lo; z < hi; z++ {
					i, j := z/c.Cols(), z%c.Cols()
					if p.Triangle == linalg.Lower && j > i || p.Triangle == linalg.Upper && i > j {
						continue
					}
					var value T
					if alpha != 0 && a.Cols() != 0 {
						var first, second T
						for k := 0; k < a.Cols(); k++ {
							ai := matrixAt(a, i, k, p.ConjugateA)
							bj := matrixAt(b, j, k, p.ConjugateB)
							if herm {
								bj = conjugate(bj)
							}
							first += ai * bj
							if two {
								bi := matrixAt(b, i, k, p.ConjugateB)
								aj := matrixAt(a, j, k, p.ConjugateA)
								if herm {
									aj = conjugate(aj)
								}
								second += bi * aj
							}
						}
						if herm && !two {
							value = scaleReal(first, alpha)
						} else {
							value = alpha * first
						}
						if two {
							coefficient := alpha
							if herm {
								coefficient = conjugate(alpha)
							}
							value += coefficient * second
						}
					}
					if beta != 0 {
						old := c.At(i, j)
						if herm && i == j {
							old = realPart(old)
						}
						if herm {
							value += scaleReal(old, beta)
						} else {
							value += beta * old
						}
					}
					if herm && i == j {
						value = realPart(value)
					}
					c.Set(i, j, value)
				}
			})
		}
	}
	triangular := func(solve bool) linalg.Level3Kernel[T] {
		return func(ctx context.Context, _ compute.KernelContext, b, a, _ view.Matrix[T], alpha, _ T, p linalg.Level3Params) error {
			if b.NumElements() == 0 {
				return ctx.Err()
			}
			if alpha == 0 {
				return elementwiseBlocks(ctx, b.NumElements(), workers, func(lo, hi int) {
					for z := lo; z < hi; z++ {
						b.Set(z/b.Cols(), z%b.Cols(), 0)
					}
				})
			}
			n := a.Rows()
			if solve && p.Diagonal == linalg.NonUnit {
				for i := 0; i < n; i++ {
					if err := ctx.Err(); err != nil {
						return err
					}
					if a.At(i, i) == 0 {
						return linalg.ErrSingular
					}
				}
			}
			return elementwiseBlocks(ctx, b.Cols(), workers, func(lo, hi int) {
				for j := lo; j < hi; j++ {
					for step := 0; step < n; step++ {
						i := step
						if solve == (p.Triangle == linalg.Upper) {
							i = n - 1 - step
						}
						start, end := 0, i
						if p.Triangle == linalg.Upper {
							start, end = i+1, n
						}
						sum := b.At(i, j)
						if solve {
							sum *= alpha
							for k := start; k < end; k++ {
								sum -= matrixAt(a, i, k, p.ConjugateA) * b.At(k, j)
							}
							if p.Diagonal == linalg.NonUnit {
								sum /= matrixAt(a, i, i, p.ConjugateA)
							}
						} else {
							if p.Diagonal == linalg.NonUnit {
								sum *= matrixAt(a, i, i, p.ConjugateA)
							}
							for k := start; k < end; k++ {
								sum += matrixAt(a, i, k, p.ConjugateA) * b.At(k, j)
							}
							sum *= alpha
						}
						b.Set(i, j, sum)
					}
				}
			})
		}
	}
	for _, v := range []struct {
		op, async dispatch.Operation[linalg.Level3Kernel[T]]
		fn        linalg.Level3Kernel[T]
	}{
		{o.GEMMExOp, o.GEMMExAsyncOp, product(false, false)},
		{o.SYMMOp, o.SYMMAsyncOp, product(true, false)},
		{o.HEMMOp, o.HEMMAsyncOp, product(true, true)},
		{o.SYRKExOp, o.SYRKExAsyncOp, rank(false, false)},
		{o.SYR2KOp, o.SYR2KAsyncOp, rank(true, false)},
		{o.HERKOp, o.HERKAsyncOp, rank(false, true)},
		{o.HER2KOp, o.HER2KAsyncOp, rank(true, true)},
		{o.TRMMOp, o.TRMMAsyncOp, triangular(false)},
		{o.TRSMExOp, o.TRSMExAsyncOp, triangular(true)},
	} {
		if err := register(r, v.op, key, v.fn); err != nil {
			return err
		}
		if err := register(r, v.async, key, v.fn); err != nil {
			return err
		}
	}
	return nil
}
