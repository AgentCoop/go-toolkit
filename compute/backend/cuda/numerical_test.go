package cuda

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/convert"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/random"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/scalar"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
	"os"
	"testing"
)

func TestNumericalCapabilities(t *testing.T) {
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	check(t, err)
	defer rt.Close()
	infos, err := rt.Devices(ctx)
	check(t, err)
	d, err := rt.Open(ctx, infos[0].ID)
	check(t, err)
	e, err := rt.Execution(d)
	check(t, err)
	t.Run("CPU", func(t *testing.T) {
		exerciseNumerical(t, e, false, elementwise.Float32(), vector.Float32(), random.Float32(), reduction.Float32(), linalg.Float32(), sparse.Float32())
		exerciseNumerical(t, e, false, elementwise.Float64(), vector.Float64(), random.Float64(), reduction.Float64(), linalg.Float64(), sparse.Float64())
		exerciseConversion(t, e, false)
		exerciseAssembly(t, e)
	})
	t.Run("CUDA", func(t *testing.T) {
		_, e, info := setupNativeCUDA(t)
		if !info.HasFeature(numericalPTX) {
			if os.Getenv("CUDA_REQUIRE_NUMERICAL_PTX") == "1" {
				t.Fatal("CUDA numerical PTX required")
			}
			t.Skip("CUDA 12.9 numerical PTX unavailable")
		}
		t.Run("FP32", func(t *testing.T) {
			exerciseNumerical(t, e, true, elementwise.Float32(), vector.Float32(), random.Float32(), reduction.Float32(), linalg.Float32(), sparse.Float32())
		})
		t.Run("FP64", func(t *testing.T) {
			exerciseNumerical(t, e, true, elementwise.Float64(), vector.Float64(), random.Float64(), reduction.Float64(), linalg.Float64(), sparse.Float64())
		})
		exerciseConversion(t, e, true)
	})
}
func numVector[T view.Scalar](t *testing.T, e *compute.Execution, gpu bool, data []T) view.Vector[T] {
	t.Helper()
	if !gpu {
		v, err := view.NewVector(e.Device(), data)
		check(t, err)
		return v
	}
	b, err := e.Allocate(context.Background(), len(data)*view.DTypeOf[T]().Size())
	check(t, err)
	t.Cleanup(func() { check(t, b.Close()) })
	v, err := view.NewBufferVector[T](b, len(data))
	check(t, err)
	check(t, transfer.Upload(context.Background(), v, data))
	return v
}
func numRead[T view.Scalar](t *testing.T, v view.Vector[T], gpu bool) []T {
	t.Helper()
	out := make([]T, v.Len())
	if gpu {
		check(t, transfer.Download(context.Background(), out, v))
	} else {
		for i := range out {
			out[i] = v.At(i)
		}
	}
	return out
}
func numAssert[T realNumber](t *testing.T, v view.Vector[T], gpu bool, want []T) {
	t.Helper()
	got := numRead(t, v, gpu)
	if len(got) != len(want) {
		t.Fatalf("length: %v != %v", got, want)
	}
	for i, x := range got {
		f, w := float64(x), float64(want[i])
		if math.IsNaN(w) {
			if !math.IsNaN(f) {
				t.Fatalf("%d: %v != NaN", i, f)
			}
			continue
		}
		if math.IsInf(w, 0) {
			if f != w {
				t.Fatalf("%d: %v != %v", i, f, w)
			}
			continue
		}
		if math.IsNaN(f) || math.Abs(f-w) > 2e-6*math.Max(1, math.Abs(w)) {
			t.Fatalf("%d: %v != %v; got %v", i, f, w, got)
		}
	}
}
func numMatrix[T realNumber](t *testing.T, v view.Vector[T], rows, cols int) view.Matrix[T] {
	d, err := v.Dense().Reshape([]int{rows, cols})
	check(t, err)
	m, err := d.AsMatrix()
	check(t, err)
	return m
}
func exerciseNumerical[T realNumber](t *testing.T, e *compute.Execution, gpu bool, el elementwise.Operations[T], v vector.Operations[T], rng random.Operations[T], red reduction.Operations[T], lin linalg.Operations[T], sp sparse.Operations[T]) {
	ctx := context.Background()
	makeV := func(x ...T) view.Vector[T] { return numVector(t, e, gpu, x) }
	x := makeV(1, 4, 9)
	out := makeV(0, 0, 0)
	s, err := e.NewStream(ctx)
	check(t, err)
	defer s.Close()
	check(t, el.SqrtAsync(ctx, s, out, x))
	check(t, s.Synchronize(ctx))
	numAssert(t, out, gpu, []T{1, 2, 3})
	check(t, el.Pow(ctx, e, out, out, 2))
	numAssert(t, out, gpu, []T{1, 4, 9})
	check(t, el.LogAsync(ctx, s, out, x))
	check(t, el.ExpAsync(ctx, s, out, out))
	check(t, s.Synchronize(ctx))
	numAssert(t, out, gpu, []T{1, 4, 9})
	check(t, el.Clamp(ctx, e, out, x, 2, 6))
	numAssert(t, out, gpu, []T{2, 4, 6})
	check(t, el.Reciprocal(ctx, e, out, x))
	numAssert(t, out, gpu, []T{1, .25, T(1.0 / 9)})
	neg := makeV(-2, T(math.NaN()), T(math.Inf(-1)))
	check(t, el.Abs(ctx, e, out, neg))
	numAssert(t, out, gpu, []T{2, T(math.NaN()), T(math.Inf(1))})
	if err := el.Clamp(ctx, e, out, x, 2, 1); !errors.Is(err, elementwise.ErrClampBounds) {
		t.Fatal(err)
	}
	// Arbitrary reversed input, with contiguous output.
	rev, err := x.Reverse()
	check(t, err)
	check(t, el.Sqrt(ctx, e, out, rev))
	numAssert(t, out, gpu, []T{3, 2, 1})
	idx := numVector(t, e, gpu, []int32{2, 0, 2})
	check(t, v.Gather(ctx, e, out, x, idx))
	numAssert(t, out, gpu, []T{9, 1, 9})
	check(t, v.Scatter(ctx, e, out, x, idx))
	numAssert(t, out, gpu, []T{4, 1, 9})
	bad := numVector(t, e, gpu, []int32{1, 99, 0})
	if err := v.Gather(ctx, e, out, x, bad); !errors.Is(err, vector.ErrIndex) {
		t.Fatalf("gather index: %v", err)
	}
	numAssert(t, out, gpu, []T{4, 1, 9})
	if err := v.Scatter(ctx, e, out, x, bad); !errors.Is(err, vector.ErrIndex) {
		t.Fatalf("scatter index: %v", err)
	}
	numAssert(t, out, gpu, []T{4, 1, 9})
	q := makeV(3, 4)
	check(t, v.NormalizeAsync(ctx, s, q))
	check(t, s.Synchronize(ctx))
	numAssert(t, q, gpu, []T{.6, .8})
	tiny := T(math.SmallestNonzeroFloat64)
	if view.DTypeOf[T]().Size() == 4 {
		tiny = T(math.SmallestNonzeroFloat32)
	}
	q = makeV(tiny, tiny)
	check(t, v.Normalize(ctx, e, q))
	numAssert(t, q, gpu, []T{T(math.Sqrt(.5)), T(math.Sqrt(.5))})
	q = makeV(0, 0)
	check(t, v.Normalize(ctx, e, q))
	numAssert(t, q, gpu, []T{0, 0})
	pair := makeV(0, 0)
	z := makeV(1, 1, 1)
	check(t, red.DotPairAsync(ctx, s, pair, x, x, z))
	check(t, s.Synchronize(ctx))
	numAssert(t, pair, gpu, []T{98, 14})
	empty := makeV()
	check(t, red.DotPair(ctx, e, pair, empty, empty, empty))
	numAssert(t, pair, gpu, []T{0, 0})
	p0, err := pair.Slice(0, 1)
	check(t, err)
	p1, err := pair.Slice(1, 2)
	check(t, err)
	p0s, err := p0.AsScalar()
	check(t, err)
	p1s, err := p1.AsScalar()
	check(t, err)
	check(t, red.DotBatch(ctx, e, []reduction.DotItem[T]{{X: x, Y: x, Result: p0s}, {X: x, Y: z, Result: p1s}}))
	numAssert(t, pair, gpu, []T{98, 14})
	normVec := numVector(t, e, gpu, []float64{0})
	normScalar, err := normVec.AsScalar()
	check(t, err)
	check(t, red.Norm2BatchAsync(ctx, s, []reduction.NormItem[T]{{X: x, Result: normScalar}}))
	check(t, s.Synchronize(ctx))
	numAssert(t, normVec, gpu, []float64{math.Sqrt(98)})
	// Random fills are deterministic with explicit seeds and logical indices.
	r1 := makeV(make([]T, 4097)...)
	r2 := makeV(make([]T, 4097)...)
	check(t, rng.Uniform(ctx, e, r1, 0xfedcba9876543210))
	check(t, rng.UniformAsync(ctx, s, r2, 0xfedcba9876543210))
	check(t, s.Synchronize(ctx))
	a, b := numRead(t, r1, gpu), numRead(t, r2, gpu)
	for i, w := range a {
		if w != b[i] || w < 0 || w >= 1 {
			t.Fatalf("uniform %d %v %v", i, w, b[i])
		}
	}
	check(t, rng.NormalAsync(ctx, s, r1, 42))
	check(t, s.Synchronize(ctx))
	a = numRead(t, r1, gpu)
	var sum, sq float64
	for _, w := range a {
		sum += float64(w)
		sq += float64(w) * float64(w)
	}
	if math.Abs(sum/float64(len(a))) > .09 || math.Abs(sq/float64(len(a))-1) > .13 {
		t.Fatalf("normal statistics: %v %v", sum/float64(len(a)), sq/float64(len(a)))
	}
	// Dense matrix copy and transpose with an explicit destination shape.
	av := makeV(1, 2, 3, 4, 5, 6)
	bv := makeV(0, 0, 0, 0, 0, 0)
	am := numMatrix(t, av, 2, 3)
	bm := numMatrix(t, bv, 3, 2)
	check(t, lin.TransposeCopyAsync(ctx, s, bm, am))
	check(t, lin.ScaleAsync(ctx, s, bm, 2))
	check(t, s.Synchronize(ctx))
	numAssert(t, bv, gpu, []T{2, 8, 4, 10, 6, 12})
	check(t, lin.Fill(ctx, e, bm, 3))
	numAssert(t, bv, gpu, []T{3, 3, 3, 3, 3, 3})
	y := makeV(0, 0)
	check(t, lin.GEMVBatchAsync(ctx, s, []linalg.GEMVBatchItem[T]{{Y: y, A: am, X: z, Alpha: 1}}))
	check(t, s.Synchronize(ctx))
	numAssert(t, y, gpu, []T{6, 15})
	cv := makeV(0, 0, 0, 0)
	cm := numMatrix(t, cv, 2, 2)
	check(t, lin.GEMMBatch(ctx, e, []linalg.GEMMBatchItem[T]{{C: cm, A: am, B: bm, Alpha: 1}}))
	numAssert(t, cv, gpu, []T{18, 18, 45, 45})
	// CSR [[2,0],[3,4]], diagonal extraction and triangular solve.
	var csr sparse.CSRMatrix[T]
	if gpu {
		a, err := sparse.NewDeviceCSR(ctx, e, 2, 2, []int32{0, 1, 3}, []int32{0, 0, 1}, []T{2, 3, 4})
		check(t, err)
		defer a.Close()
		csr = a
	}
	if !gpu {
		a, err := view.NewCSR(e.Device(), 2, 2, []int32{0, 1, 3}, []int32{0, 0, 1}, []T{2, 3, 4})
		check(t, err)
		h, err := sparse.Host(a)
		check(t, err)
		csr = h
	}
	check(t, sp.DiagonalAsync(ctx, s, y, csr))
	check(t, s.Synchronize(ctx))
	numAssert(t, y, gpu, []T{2, 4})
	rhs := makeV(2, 11)
	check(t, sp.TRSV(ctx, e, rhs, csr, linalg.Lower, false))
	numAssert(t, rhs, gpu, []T{1, 2})
	newVal := makeV(0)
	last := numVector(t, e, gpu, []int32{2})
	check(t, sp.UpdateValuesAt(ctx, e, csr, last, newVal))
	if err := sp.TRSV(ctx, e, rhs, csr, linalg.Lower, false); !errors.Is(err, linalg.ErrSingular) {
		t.Fatalf("sparse singular: %v", err)
	}
	numAssert(t, rhs, gpu, []T{1, 2})
}
func exerciseConversion(t *testing.T, e *compute.Execution, gpu bool) {
	ctx := context.Background()
	a := numVector(t, e, gpu, []float32{1, -2, 3.5})
	b := numVector(t, e, gpu, []float64{0, 0, 0})
	c := numVector(t, e, gpu, []float32{0, 0, 0})
	s, err := e.NewStream(ctx)
	check(t, err)
	defer s.Close()
	check(t, convert.Float32ToFloat64().ConvertAsync(ctx, s, b, a))
	check(t, convert.Float64ToFloat32().ConvertAsync(ctx, s, c, b))
	check(t, s.Synchronize(ctx))
	numAssert(t, c, gpu, []float32{1, -2, 3.5})
	b0, err := b.Slice(0, 1)
	check(t, err)
	b1, err := b.Slice(1, 2)
	check(t, err)
	x, err := b0.AsScalar()
	check(t, err)
	y, err := b1.AsScalar()
	check(t, err)
	ops := scalar.Float64()
	check(t, ops.DivAsync(ctx, s, y, x))
	check(t, ops.AbsAsync(ctx, s, y, y))
	check(t, ops.SqrtAsync(ctx, s, y, y))
	check(t, s.Synchronize(ctx))
	numAssert(t, b, gpu, []float64{1, math.Sqrt(2), 3.5})
}
func exerciseAssembly(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	coo, err := view.NewCOO(e.Device(), 2, 3, []int{1, 0, 0, 1}, []int{2, 1, 1, 0}, []float64{4, 2, 3, 1})
	check(t, err)
	a, err := sparse.COOToCSR(ctx, coo)
	check(t, err)
	if a.NNZ() != 3 || a.Values()[0] != 5 || a.Indices()[0] != 1 {
		t.Fatalf("CSR assembly %v %v", a.Indices(), a.Values())
	}
	c, err := sparse.CSRToCSC(ctx, a)
	check(t, err)
	if c.Rows() != 2 || c.Cols() != 3 || c.Values()[0] != 1 || c.Values()[1] != 5 || c.Values()[2] != 4 {
		t.Fatalf("CSC conversion: %v", c.Values())
	}
}

func TestNumericalComplexCPU(t *testing.T) {
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	check(t, err)
	defer rt.Close()
	infos, err := rt.Devices(ctx)
	check(t, err)
	d, err := rt.Open(ctx, infos[0].ID)
	check(t, err)
	e, err := rt.Execution(d)
	check(t, err)
	x := numVector(t, e, false, []complex128{3 + 4i, 0})
	check(t, vector.Complex128().Normalize(ctx, e, x))
	if z := x.At(0); math.Abs(real(z)-.6) > 1e-14 || math.Abs(imag(z)-.8) > 1e-14 {
		t.Fatal(z)
	}
	a := numVector(t, e, false, []complex64{1 + 2i, 3 - 4i})
	z := numVector(t, e, false, []complex128{0, 0})
	check(t, convert.Complex64ToComplex128().Convert(ctx, e, z, a))
	if z.At(0) != 1+2i || z.At(1) != 3-4i {
		t.Fatal(z.At(0), z.At(1))
	}
	result := numVector(t, e, false, []complex128{0, 0})
	check(t, reduction.Complex128().DotPair(ctx, e, result, z, z, z))
	if result.At(0) != (-10-20i) || result.At(1) != (-10-20i) {
		t.Fatal(result.At(0), result.At(1))
	}
	idx := numVector(t, e, false, []int32{1, 0})
	check(t, vector.Complex128().Gather(ctx, e, result, z, idx))
	if result.At(0) != 3-4i || result.At(1) != 1+2i {
		t.Fatal(result.At(0), result.At(1))
	}
	csr, err := view.NewCSR(e.Device(), 2, 2, []int{0, 1, 3}, []int{0, 0, 1}, []complex128{1 + 1i, 2, 1})
	check(t, err)
	host, err := sparse.Host(csr)
	check(t, err)
	rhs := numVector(t, e, false, []complex128{2i, 3 + 2i})
	check(t, sparse.Complex128().TRSV(ctx, e, rhs, host, linalg.Lower, false))
	if rhs.At(0) != 1+1i || rhs.At(1) != 1 {
		t.Fatal(rhs.At(0), rhs.At(1))
	}
}
func TestNumericalDeviceAlias(t *testing.T) {
	_, e, info := setupNativeCUDA(t)
	if !info.HasFeature(numericalPTX) {
		t.Skip("extended PTX unavailable")
	}
	ctx := context.Background()
	b, err := e.Allocate(ctx, 16)
	check(t, err)
	defer b.Close()
	f32, err := view.NewBufferVector[float32](b, 2)
	check(t, err)
	f64, err := view.NewBufferVector[float64](b, 2)
	check(t, err)
	if err := convert.Float32ToFloat64().Convert(ctx, e, f64, f32); !errors.Is(err, vector.ErrAliasing) {
		t.Fatal(err)
	}
	// Sparse structural arrays must not be used as numeric output, even
	// when the destination's scalar dtype differs.
	a, err := sparse.NewDeviceCSR(ctx, e, 2, 2, []int32{0, 1, 2}, []int32{0, 1}, []float32{2, 3})
	check(t, err)
	defer a.Close()
	off, _, _ := a.DeviceStructure()
	y, err := view.NewBufferVector[float32](off.Buffer(), 2)
	check(t, err)
	x := numVector(t, e, true, []float32{1, 2})
	if err := sparse.Float32().SpMV(ctx, e, y, a, x, 1, 0); !errors.Is(err, vector.ErrAliasing) {
		t.Fatal(err)
	}
	if err := sparse.Float32().Diagonal(ctx, e, y, a); !errors.Is(err, vector.ErrAliasing) {
		t.Fatal(err)
	}
}
