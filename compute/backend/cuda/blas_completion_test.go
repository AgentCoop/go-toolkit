package cuda

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"os"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func TestBLASCompletion(t *testing.T) {
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	check(t, err)
	defer func() { check(t, rt.Close()) }()
	ds, err := rt.Devices(ctx)
	check(t, err)
	d, err := rt.Open(ctx, ds[0].ID)
	check(t, err)
	e, err := rt.Execution(d)
	check(t, err)
	run := func(t *testing.T, e *compute.Execution, gpu bool) {
		t.Run("FP32", func(t *testing.T) { checkResidentBLAS(t, e, gpu, vector.Float32(), linalg.Float32()) })
		t.Run("FP64", func(t *testing.T) { checkResidentBLAS(t, e, gpu, vector.Float64(), linalg.Float64()) })
		t.Run("Complex64", func(t *testing.T) { checkResidentBLAS(t, e, gpu, vector.Complex64(), linalg.Complex64()) })
		t.Run("Complex128", func(t *testing.T) { checkResidentBLAS(t, e, gpu, vector.Complex128(), linalg.Complex128()) })
	}
	t.Run("CPU", func(t *testing.T) { run(t, e, false) })
	t.Run("CUDA", func(t *testing.T) {
		_, e, info := setupNativeCUDA(t)
		if !info.HasFeature(numericalPTX) {
			if os.Getenv("CUDA_REQUIRE_NUMERICAL_PTX") == "1" {
				t.Fatal("numerical PTX required")
			}
			t.Skip("numerical PTX unavailable")
		}
		run(t, e, true)
	})
}

func checkResidentBLAS[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o vector.Operations[T], m linalg.Operations[T]) {
	ctx := context.Background()
	s, err := e.NewStream(ctx)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	for _, ab := range [][2]complex128{{3 + 2i, 4 - 1i}, {0, 4 - 1i}, {3 + 2i, 0}, {0, 0}, {-3, -4}} {
		a, b := l3Cast[T](ab[0]), l3Cast[T](ab[1])
		in, readIn := blasTestVector(t, e, gpu, []T{a, b})
		p, readP := blasTestVector(t, e, gpu, make([]T, 4))
		x, readX := blasTestVector(t, e, gpu, []T{a})
		y, readY := blasTestVector(t, e, gpu, []T{b})
		check(t, o.ROTGIntoAsync(ctx, s, p, in))
		check(t, o.ROTFromAsync(ctx, s, x, y, p))
		check(t, s.Synchronize(ctx))
		g := vector.ROTG(a, b)
		blasTestEqual(t, "resident ROTG", readP(), []complex128{complex(g.C, 0), l3Wide(g.S), l3Wide(g.R), l3Wide(g.Z)})
		blasTestEqual(t, "resident ROT x", readX(), []complex128{l3Wide(g.R)})
		blasTestEqual(t, "resident ROT y", readY(), []complex128{0})
		blasTestEqual(t, "ROTG input", readIn(), []complex128{l3Wide(a), l3Wide(b)})
		check(t, o.ROTGInto(ctx, e, p, in))
		if err := o.ROTFrom(ctx, e, x, x, p); !errors.Is(err, vector.ErrAliasing) {
			t.Fatalf("rotation alias: %v", err)
		}
	}
	if !view.DTypeOf[T]().IsComplex() {
		for _, v := range [][4]float64{{2, 3, 4, .5}, {1, 3, 1, 7}, {2, 3, 4, 0}, {-1, 2, 3, 4}, {1e-10, 1e10, 2, 3}} {
			in, _ := blasTestVector(t, e, gpu, blasTestCast[T](complex(v[0], 0), complex(v[1], 0), complex(v[2], 0), complex(v[3], 0)))
			p, readP := blasTestVector(t, e, gpu, make([]T, 7))
			x, rx := blasTestVector(t, e, gpu, []T{2, 3})
			y, ry := blasTestVector(t, e, gpu, []T{4, 5})
			check(t, o.ROTMGIntoAsync(ctx, s, p, in))
			check(t, o.ROTMFromAsync(ctx, s, x, y, p))
			check(t, s.Synchronize(ctx))
			d1, d2, x1, h, err := vector.ROTMG(real(l3Wide(l3Cast[T](complex(v[0], 0)))), real(l3Wide(l3Cast[T](complex(v[1], 0)))), v[2], v[3])
			check(t, err)
			blasTestEqual(t, "resident ROTMG", readP(), []complex128{complex(d1, 0), complex(d2, 0), complex(x1, 0), complex(h.H11, 0), complex(h.H12, 0), complex(h.H21, 0), complex(h.H22, 0)})
			blasTestEqual(t, "resident ROTM x", rx(), []complex128{complex(2*h.H11+4*h.H12, 0), complex(3*h.H11+5*h.H12, 0)})
			blasTestEqual(t, "resident ROTM y", ry(), []complex128{complex(2*h.H21+4*h.H22, 0), complex(3*h.H21+5*h.H22, 0)})
		}
		in, _ := blasTestVector(t, e, gpu, blasTestCast[T](complex(math.Inf(1), 0), 2, 3, 4))
		p, rp := blasTestVector(t, e, gpu, []T{1, 2, 3, 4, 5, 6, 7})
		if err := o.ROTMGInto(ctx, e, p, in); !errors.Is(err, vector.ErrRotation) {
			t.Fatalf("nonfinite ROTMG: %v", err)
		}
		blasTestEqual(t, "failed ROTMG unchanged", rp(), []complex128{1, 2, 3, 4, 5, 6, 7})
		failed, err := e.NewStream(ctx)
		check(t, err)
		check(t, o.ROTMGIntoAsync(ctx, failed, p, in))
		if err := failed.Synchronize(ctx); !errors.Is(err, vector.ErrRotation) {
			t.Fatalf("async nonfinite ROTMG: %v", err)
		}
		_ = failed.Close()
		blasTestEqual(t, "async failed ROTMG unchanged", rp(), []complex128{1, 2, 3, 4, 5, 6, 7})
	} else {
		checkComplexLegacy(t, e, gpu, o, s)
	}
	// Partial tiles, signed row strides, transposed/conjugated operands,
	// alpha/beta zero bypasses, and both GEMM entry points.
	a := refCast[T](refData(23, 19, 1))
	b := refCast[T](refData(23, 35, 3))
	av, _ := l3Matrix[T](t, e, gpu, a)
	bv, _ := l3Matrix[T](t, e, gpu, b)
	c := refCast[T](refData(19, 35, 4))
	cv, rc := l3Matrix[T](t, e, gpu, c)
	alpha, beta := l3Cast[T](1.25+.5i), l3Cast[T](-.25+.125i)
	check(t, m.GEMMExAsync(ctx, s, cv, av, bv, alpha, beta, linalg.GEMMOptions{TransA: linalg.ConjTrans}))
	check(t, s.Synchronize(ctx))
	want := refAdd(refScale(refMul(refTranspose(a, linalg.ConjTrans), b), l3Wide(alpha)), refScale(c, l3Wide(beta)))
	l3Compare[T](t, "tiled conjugate GEMM", rc(), want)
	a2 := refTranspose(a, linalg.Trans)
	a2v, _ := l3Matrix[T](t, e, gpu, a2)
	poison := refData(19, 35, 0)
	for i := range poison.v {
		poison.v[i] = complex(math.NaN(), math.NaN())
	}
	dest, read := l3Matrix[T](t, e, gpu, poison)
	check(t, m.GEMM(ctx, e, dest, a2v, bv, alpha, 0))
	l3Compare[T](t, "legacy tiled GEMM", read(), refScale(refMul(a2, b), l3Wide(alpha)))
	for i := range a2.v {
		a2.v[i] = complex(math.NaN(), math.NaN())
	}
	ap, _ := l3Matrix[T](t, e, gpu, a2)
	check(t, m.GEMMEx(ctx, e, dest, ap, bv, 0, 0, linalg.GEMMOptions{}))
	l3Compare[T](t, "tiled alpha zero", read(), refMatrix{19, 35, make([]complex128, 19*35)})
	// Legacy portable paths follow the same zero-contraction and zero-alpha
	// contracts as the extended APIs, even when unused operands contain NaN.
	a0, _ := l3Matrix[T](t, e, gpu, refData(2, 0, 0))
	b0, _ := l3Matrix[T](t, e, gpu, refData(0, 2, 0))
	init := refCast[T](refData(2, 2, 3))
	c0, rc0 := l3Matrix[T](t, e, gpu, init)
	nan := l3Cast[T](complex(math.NaN(), 0))
	check(t, m.GEMM(ctx, e, c0, a0, b0, nan, beta))
	l3Compare[T](t, "legacy empty GEMM", rc0(), refScale(init, l3Wide(beta)))
	x0, _ := blasTestVector(t, e, gpu, []T{})
	y0, ry0 := blasTestVector(t, e, gpu, []T{1, 2})
	check(t, m.GEMV(ctx, e, y0, a0, x0, nan, beta))
	blasTestEqual(t, "legacy empty GEMV", ry0(), []complex128{l3Wide(beta), 2 * l3Wide(beta)})
	xn, _ := blasTestVector(t, e, gpu, []T{nan, nan})
	yn, _ := blasTestVector(t, e, gpu, []T{nan, nan})
	before := rc0()
	check(t, m.GER(ctx, e, c0, xn, yn, 0))
	l3Compare[T](t, "legacy zero GER", rc0(), before)

}

func checkComplexLegacy[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o vector.Operations[T], s *compute.Stream) {
	ctx := context.Background()
	x, readX := blasTestVector(t, e, gpu, blasTestCast[T](2+1i, -1+2i, 3-1i))
	y, readY := blasTestVector(t, e, gpu, make([]T, 3))
	a := l3Cast[T](1 + 2i)
	b := l3Cast[T](-.5 + .25i)
	sc, _ := blasTestVector(t, e, gpu, []T{a})
	result, readSum := blasTestVector(t, e, gpu, []T{0})
	check(t, o.Fill(ctx, e, y, a))
	check(t, o.AXPBY(ctx, e, y, x, a, b))
	xs := readX()
	want := make([]complex128, len(xs))
	for i, v := range xs {
		want[i] = l3Wide(a)*l3Wide(v) + l3Wide(b)*l3Wide(a)
	}
	blasTestEqual(t, "complex AXPBY", readY(), want)
	check(t, o.AddAsync(ctx, s, y, x))
	check(t, o.SubAsync(ctx, s, y, x))
	check(t, o.MulAsync(ctx, s, y, x))
	check(t, o.DivAsync(ctx, s, y, x))
	check(t, o.ScaleByScalarAsync(ctx, s, y, sc))
	check(t, o.AXPYByScalarAsync(ctx, s, y, x, sc))
	check(t, o.SumAsync(ctx, s, y, result))
	check(t, s.Synchronize(ctx))
	var sum complex128
	for i, v := range xs {
		want[i] = l3Wide(a)*want[i] + l3Wide(a)*l3Wide(v)
		sum += want[i]
	}
	blasTestEqual(t, "complex resident scalar chain", readY(), want)
	blasTestEqual(t, "complex resident Sum", readSum(), []complex128{sum})
	got, err := o.Sum(ctx, e, y)
	check(t, err)
	if cmplx.Abs(l3Wide(got)-sum) > 1e-4 {
		t.Fatalf("complex synchronous Sum: got %v want %v", got, sum)
	}
	check(t, o.FillAsync(ctx, s, y, b))
	check(t, s.Synchronize(ctx))
	blasTestEqual(t, "complex async Fill", readY(), []complex128{l3Wide(b), l3Wide(b), l3Wide(b)})
}
