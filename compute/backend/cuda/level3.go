package cuda

import (
	"context"
	"math"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Extended BLAS CUDA kernels use double-valued ABI coefficients with their
// imaginary parts encoded in the two otherwise-unused uint64 slots.
func blasCoefficient[T vector.Number](v T) (float64, float64) {
	switch x := any(v).(type) {
	case float32:
		return float64(x), 0
	case float64:
		return x, 0
	case complex64:
		return float64(real(x)), float64(imag(x))
	case complex128:
		return real(x), imag(x)
	default:
		panic("unsupported BLAS dtype")
	}
}

func level3Flags(p linalg.Level3Params) uint64 {
	var flags uint64
	if p.Triangle == linalg.Upper {
		flags |= 1
	}
	if p.Side == linalg.Right {
		flags |= 2
	}
	if p.Diagonal == linalg.Unit {
		flags |= 4
	}
	if p.ConjugateA {
		flags |= 8
	}
	if p.ConjugateB {
		flags |= 16
	}
	return flags
}

func bindMatrix[T vector.Number](v view.Matrix[T], slot uint8) numericBinding {
	return numericBinding{v, view.DTypeOf[T]().Size(), slot}
}

func level3Kernel[T vector.Number](name, suffix string) linalg.Level3Kernel[T] {
	return func(ctx context.Context, k compute.KernelContext, c, a, b view.Matrix[T], alpha, beta T, p linalg.Level3Params) error {
		ar, ai := blasCoefficient(alpha)
		br, bi := blasCoefficient(beta)
		args := launchArgs{
			n: c.NumElements(), ys: c.RowStride(), cs: c.ColStride(), cols: c.Cols(),
			xs: a.RowStride(), rs: a.ColStride(), inner: a.Cols(),
			br: b.RowStride(), bc: b.ColStride(), alpha: ar, beta: br,
			offsets: math.Float64bits(ai), indices: math.Float64bits(bi), flags: level3Flags(p),
		}
		var checked error
		var preflight string
		bindings := []numericBinding{bindMatrix(c, outSlot), bindMatrix(a, inputSlot)}
		switch name {
		case "symm", "hemm":
			args.inner = a.Rows()
		case "trmm", "trsm":
			args.n = c.Cols()
			args.inner = c.Rows()
			if c.NumElements() == 0 {
				args.n = 0
			}
			if name == "trsm" {
				checked = linalg.ErrSingular
				preflight = "l3_tri_check_" + suffix
			}
		}
		if name != "trmm" && name != "trsm" {
			bindings = append(bindings, bindMatrix(b, auxSlot))
		}
		entry := name
		if name == "gemm" && c.Rows() >= 16 && c.Cols() >= 16 && a.Cols() >= 16 {
			entry = "gemm_tiled"
		}
		return runNumericalWithCheck(ctx, k, "l3_"+entry+"_"+suffix, preflight, args, checked, bindings...)
	}
}

func registerLevel3[T vector.Number](r *dispatch.Registry, o linalg.Operations[T], suffix string) error {
	if err := registerLevel2(r, o, suffix); err != nil {
		return err
	}
	key := numericKey[T](descriptor.Strided)
	for _, v := range []struct {
		name      string
		op, async dispatch.Operation[linalg.Level3Kernel[T]]
	}{
		{"gemm", o.GEMMExOp, o.GEMMExAsyncOp}, {"symm", o.SYMMOp, o.SYMMAsyncOp},
		{"hemm", o.HEMMOp, o.HEMMAsyncOp}, {"syrk", o.SYRKExOp, o.SYRKExAsyncOp},
		{"syr2k", o.SYR2KOp, o.SYR2KAsyncOp}, {"herk", o.HERKOp, o.HERKAsyncOp},
		{"her2k", o.HER2KOp, o.HER2KAsyncOp}, {"trmm", o.TRMMOp, o.TRMMAsyncOp},
		{"trsm", o.TRSMExOp, o.TRSMExAsyncOp},
	} {
		if err := numericPair(r, key, v.op, v.async, level3Kernel[T](v.name, suffix)); err != nil {
			return err
		}
	}
	// Keep the portable real GEMM for small problems and older drivers.
	{
		fn := level3Kernel[T]("gemm", suffix)
		gemm := linalg.GEMMKernel[T](func(c context.Context, k compute.KernelContext, out, a, b view.Matrix[T], alpha, beta T) error {
			return fn(c, k, out, a, b, alpha, beta, linalg.Level3Params{})
		})
		if view.DTypeOf[T]().IsComplex() {
			if err := numericPair(r, key, o.GEMMOp, o.GEMMAsyncOp, gemm); err != nil {
				return err
			}
		} else {
			for _, op := range []dispatch.Operation[linalg.GEMMKernel[T]]{o.GEMMOp, o.GEMMAsyncOp} {
				if err := dispatch.Register(r, op, key, dispatch.Candidate[linalg.GEMMKernel[T]]{
					ID: "cuda-tiled-gemm", Driver: driverName, Requires: []device.Feature{numericalPTX}, Priority: 10, Deterministic: true, Kernel: gemm,
					Supports: func(q dispatch.Request) bool {
						return len(q.Operands) == 3 && len(q.Operands[0].Shape) == 2 && len(q.Operands[1].Shape) == 2 && q.Operands[0].Shape[0] >= 16 && q.Operands[0].Shape[1] >= 16 && q.Operands[1].Shape[1] >= 16
					},
				}); err != nil {
					return err
				}
			}
		}
	}
	if view.DTypeOf[T]().IsComplex() {
		solve := level3Kernel[T]("trsm", suffix)
		trsm := linalg.TRSMKernel[T](func(c context.Context, k compute.KernelContext, b, a view.Matrix[T], tri linalg.Triangle, unit bool) error {
			p := linalg.Level3Params{Triangle: tri}
			if unit {
				p.Diagonal = linalg.Unit
			}
			return solve(c, k, b, a, b, T(1), T(0), p)
		})
		if err := numericPair(r, key, o.TRSMOp, o.TRSMAsyncOp, trsm); err != nil {
			return err
		}
	}
	return nil
}
