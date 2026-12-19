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
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Use reversed, non-unit stride with padding to exercise the logical-vector
// contract rather than merely testing contiguous storage.
func blasTestVector[T view.Scalar](t *testing.T, e *compute.Execution, gpu bool, input []T) (view.Vector[T], func() []T) {
	t.Helper()
	ctx := context.Background()
	data := make([]T, 2*len(input)+1)
	offset := 0
	if len(input) > 0 {
		offset = 2*len(input) - 1
	}
	for i, v := range input {
		data[offset-2*i] = v
	}
	var v view.Vector[T]
	var read func()
	if gpu {
		b, err := e.Allocate(ctx, len(data)*view.DTypeOf[T]().Size())
		check(t, err)
		t.Cleanup(func() { check(t, b.Close()) })
		raw, err := view.NewBufferVector[T](b, len(data))
		check(t, err)
		check(t, transfer.Upload(ctx, raw, data))
		d, err := descriptor.NewStrided(view.DTypeOf[T](), descriptor.Shape{len(input)}, []int{-2})
		check(t, err)
		dense, err := view.FromBuffer[T](b, offset, d)
		check(t, err)
		v, err = dense.AsVector()
		check(t, err)
		read = func() { check(t, transfer.Download(ctx, data, raw)) }
	} else {
		var err error
		v, err = view.NewStridedVector(e.Device(), data, offset, len(input), -2)
		check(t, err)
		read = func() {}
	}
	return v, func() []T {
		read()
		for i := 0; i < len(data); i += 2 {
			if data[i] != *new(T) {
				t.Fatalf("vector padding modified at %d: %v", i, data[i])
			}
		}
		out := make([]T, len(input))
		for i := range out {
			out[i] = data[offset-2*i]
		}
		return out
	}
}
func blasTestEqual[T vector.Number](t *testing.T, label string, got []T, want []complex128) {
	t.Helper()
	r := refMatrix{1, len(got), make([]complex128, len(got))}
	for i, v := range got {
		r.v[i] = l3Wide(v)
	}
	l3Compare[T](t, label, r, refMatrix{1, len(want), want})
}
func blasTestCast[T vector.Number](v ...complex128) []T {
	x := make([]T, len(v))
	for i, w := range v {
		x[i] = l3Cast[T](w)
	}
	return x
}
func TestBLASConformance(t *testing.T) {
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	check(t, err)
	t.Cleanup(func() { check(t, rt.Close()) })
	ds, err := rt.Devices(ctx)
	check(t, err)
	d, err := rt.Open(ctx, ds[0].ID)
	check(t, err)
	e, err := rt.Execution(d)
	check(t, err)
	run := func(t *testing.T, e *compute.Execution, gpu bool) {
		t.Run("FP32", func(t *testing.T) { checkBLAS1(t, e, gpu, vector.Float32()); checkBLAS2(t, e, gpu, linalg.Float32()) })
		t.Run("FP64", func(t *testing.T) { checkBLAS1(t, e, gpu, vector.Float64()); checkBLAS2(t, e, gpu, linalg.Float64()) })
		t.Run("Complex64", func(t *testing.T) {
			checkBLAS1(t, e, gpu, vector.Complex64())
			checkBLAS2(t, e, gpu, linalg.Complex64())
		})
		t.Run("Complex128", func(t *testing.T) {
			checkBLAS1(t, e, gpu, vector.Complex128())
			checkBLAS2(t, e, gpu, linalg.Complex128())
		})
		t.Run("NumericalEdges", func(t *testing.T) { checkBLASEdges(t, e, gpu) })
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
func checkBLAS1[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o vector.Operations[T]) {
	ctx := context.Background()
	s, err := e.NewStream(ctx)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	a := blasTestCast[T](1+2i, -3+1i, 2-2i)
	b := blasTestCast[T](2-1i, 1+3i, -2+1i)
	x, xread := blasTestVector(t, e, gpu, a)
	y, yread := blasTestVector(t, e, gpu, b)
	var abs, n2 float64
	var dot, dotc complex128
	var best float64 = -1
	var index int
	for i, u := range a {
		v, w := l3Wide(u), l3Wide(b[i])
		m := math.Abs(real(v)) + math.Abs(imag(v))
		abs += m
		n2 += cmplx.Abs(v) * cmplx.Abs(v)
		dot += v * w
		dotc += cmplx.Conj(v) * w
		if m > best {
			index = i
			best = m
		}
	}
	got, err := o.ASUM(ctx, e, x)
	check(t, err)
	if got != abs {
		t.Fatalf("ASUM %v != %v", got, abs)
	}
	i, err := o.IAMAX(ctx, e, x)
	check(t, err)
	if i != index {
		t.Fatalf("IAMAX %d != %d", i, index)
	}
	n, err := o.Norm2(ctx, e, x)
	check(t, err)
	if math.Abs(n-math.Sqrt(n2)) > 1e-5 {
		t.Fatalf("NRM2 %v != %v", n, math.Sqrt(n2))
	}
	v, err := o.Dot(ctx, e, x, y)
	check(t, err)
	blasTestEqual(t, "DOT", []T{v}, []complex128{dot})
	v, err = o.DotConj(ctx, e, x, y)
	check(t, err)
	blasTestEqual(t, "DOTC", []T{v}, []complex128{dotc})
	ar, readAbs := blasTestVector(t, e, gpu, []float64{-1})
	ir, readIndex := blasTestVector(t, e, gpu, []int64{-1})
	dr, readDot := blasTestVector(t, e, gpu, []T{0})
	check(t, o.ASUMAsync(ctx, s, x, ar))
	check(t, o.IAMAXAsync(ctx, s, x, ir))
	check(t, o.DotConjAsync(ctx, s, x, y, dr))
	check(t, s.Synchronize(ctx))
	if readAbs()[0] != abs || readIndex()[0] != int64(index) {
		t.Fatal("resident ASUM/IAMAX mismatch")
	}
	blasTestEqual(t, "resident DOTC", readDot(), []complex128{dotc})
	// A complex sine has a nonzero imaginary component; output must be
	// computed from the original pair, not the already updated x.
	sine := l3Cast[T](0.6 + 0.2i)
	c := 0.8
	check(t, o.ROTAsync(ctx, s, x, y, c, sine))
	check(t, s.Synchronize(ctx))
	wx, wy := make([]complex128, len(a)), make([]complex128, len(a))
	for i, u := range a {
		v, w := l3Wide(u), l3Wide(b[i])
		ss := l3Wide(sine)
		wx[i] = complex(c, 0)*v + ss*w
		wy[i] = complex(c, 0)*w - cmplx.Conj(ss)*v
	}
	blasTestEqual(t, "ROT x", xread(), wx)
	blasTestEqual(t, "ROT y", yread(), wy)
	check(t, o.Swap(ctx, e, x, y))
	blasTestEqual(t, "SWAP x", xread(), wy)
	blasTestEqual(t, "SWAP y", yread(), wx)
	check(t, o.Copy(ctx, e, x, y))
	blasTestEqual(t, "COPY", xread(), wx)
	check(t, o.Scale(ctx, e, x, T(2)))
	for i := range wx {
		wx[i] *= 2
	}
	blasTestEqual(t, "SCAL", xread(), wx)
	check(t, o.AXPY(ctx, e, y, x, T(-1)))
	for i := range wx {
		wx[i] *= -0.5
	}
	blasTestEqual(t, "AXPY", yread(), wx)
	if view.DTypeOf[T]() == descriptor.Float32 {
		x, _ := blasTestVector(t, e, gpu, []float32{16777216, 1, -16777216})
		y, _ := blasTestVector(t, e, gpu, []float32{1, 1, 1})
		d, err := vector.Float32().DSDOT(ctx, e, x, y)
		check(t, err)
		if d != 1 {
			t.Fatalf("DSDOT lost precision: %v", d)
		}
		f, err := vector.Float32().SDSDOT(ctx, e, x, y, 2)
		check(t, err)
		if f != 3 {
			t.Fatalf("SDSDOT: %v", f)
		}
	}
	empty, _ := blasTestVector(t, e, gpu, []T{})
	if _, err := o.IAMAX(ctx, e, empty); !errors.Is(err, vector.ErrEmptyReduction) {
		t.Fatalf("empty IAMAX: %v", err)
	}
	check(t, o.ASUMAsync(ctx, s, empty, ar))
	check(t, s.Synchronize(ctx))
	if readAbs()[0] != 0 {
		t.Fatal("empty ASUM did not write zero")
	}
}
func checkBLAS2[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o linalg.Operations[T]) {
	ctx := context.Background()
	s, err := e.NewStream(ctx)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	// Independently specified full, band and packed representations of
	// the same 3x3 upper-triangular matrix.
	full := refCast[T](refMatrix{3, 3, []complex128{2, 3 + 1i, 0, 0, 4, 5 - 2i, 0, 0, 6}})
	a, _ := l3Matrix[T](t, e, gpu, full)
	band, _ := l3Matrix[T](t, e, gpu, refMatrix{2, 3, []complex128{999, 3 + 1i, 5 - 2i, 2, 4, 6}})
	packed, _ := blasTestVector(t, e, gpu, blasTestCast[T](2, 3+1i, 4, 0, 5-2i, 6))
	for _, trans := range []linalg.Transpose{linalg.NoTrans, linalg.Trans, linalg.ConjTrans} {
		logical := refTranspose(full, trans)
		initial := refCast[T](refMatrix{3, 1, []complex128{1, 2, -1}})
		want := refMul(logical, initial).v
		for _, kind := range []string{"full", "band", "packed"} {
			t.Run(kind, func(t *testing.T) {
				x, read := blasTestVector(t, e, gpu, blasTestCast[T](initial.v...))
				switch kind {
				case "full":
					check(t, o.TRMV(ctx, e, x, a, linalg.Upper, trans, linalg.NonUnit))
				case "band":
					check(t, o.TBMV(ctx, e, x, band, 1, linalg.Upper, trans, linalg.NonUnit))
				case "packed":
					check(t, o.TPMV(ctx, e, x, packed, linalg.Upper, trans, linalg.NonUnit))
				}
				blasTestEqual(t, "triangular multiply", read(), want)
				switch kind {
				case "full":
					check(t, o.TRSVExAsync(ctx, s, x, a, linalg.Upper, trans, linalg.NonUnit))
				case "band":
					check(t, o.TBSVAsync(ctx, s, x, band, 1, linalg.Upper, trans, linalg.NonUnit))
				case "packed":
					check(t, o.TPSVAsync(ctx, s, x, packed, linalg.Upper, trans, linalg.NonUnit))
				}
				check(t, s.Synchronize(ctx))
				blasTestEqual(t, "triangular solve", read(), initial.v)
			})
		}
	}
	x, _ := blasTestVector(t, e, gpu, blasTestCast[T](1, 2, 3))
	y, read := blasTestVector(t, e, gpu, blasTestCast[T](4, 5, 6))
	// General band matrix with one superdiagonal. beta != 0 tests
	// accumulation; the physical padding must not be interpreted as data.
	check(t, o.GBMVAsync(ctx, s, y, band, x, 3, 0, 1, T(2), T(-1), linalg.NoTrans))
	check(t, s.Synchronize(ctx))
	want := refMul(full, refMatrix{3, 1, []complex128{1, 2, 3}}).v
	for i := range want {
		want[i] = 2*want[i] - complex(float64(4+i), 0)
	}
	blasTestEqual(t, "GBMV", read(), want)
	// Hermitian reflection (diagonal remains real) and packed storage.
	for _, herm := range []bool{false, true} {
		h := refMatrix{3, 3, append([]complex128(nil), full.v...)}
		for i := 0; i < 3; i++ {
			for j := 0; j < i; j++ {
				v := h.at(j, i)
				if herm {
					v = cmplx.Conj(v)
				}
				h.v[3*i+j] = v
			}
		}
		out, readOut := blasTestVector(t, e, gpu, blasTestCast[T](0, 0, 0))
		want := refMul(h, refMatrix{3, 1, []complex128{1, 2, 3}}).v
		if herm {
			check(t, o.HPMV(ctx, e, out, packed, x, T(1), T(0), linalg.Upper))
		} else {
			check(t, o.SPMV(ctx, e, out, packed, x, T(1), T(0), linalg.Upper))
		}
		blasTestEqual(t, "packed MV", readOut(), want)
		if herm {
			check(t, o.HBMV(ctx, e, out, band, x, 1, T(1), T(0), linalg.Upper))
		} else {
			check(t, o.SBMV(ctx, e, out, band, x, 1, T(1), T(0), linalg.Upper))
		}
		blasTestEqual(t, "band MV", readOut(), want)
		if herm {
			check(t, o.HEMV(ctx, e, out, a, x, T(1), T(0), linalg.Upper))
		} else {
			check(t, o.SYMV(ctx, e, out, a, x, T(1), T(0), linalg.Upper))
		}
		blasTestEqual(t, "full MV", readOut(), want)
	}
	// Rank-two update of packed upper: the other triangle is not materialized.
	p, pr := blasTestVector(t, e, gpu, blasTestCast[T](0, 0, 0, 0, 0, 0))
	z, _ := blasTestVector(t, e, gpu, blasTestCast[T](2+1i, 1, 3-1i))
	check(t, o.HPR2Async(ctx, s, p, x, z, T(2), linalg.Upper))
	check(t, s.Synchronize(ctx))
	want = want[:0]
	zz := blasTestCast[T](2+1i, 1, 3-1i)
	for j := 0; j < 3; j++ {
		for i := 0; i <= j; i++ {
			w := 2 * (complex(float64(i+1), 0)*cmplx.Conj(l3Wide(zz[j])) + l3Wide(zz[i])*complex(float64(j+1), 0))
			want = append(want, w)
		}
	}
	blasTestEqual(t, "HPR2", pr(), want)
}

// Exercise cases where componentwise scaling and norm accumulation matter,
// rather than just comparing against straightforward finite arithmetic.
func checkBLASEdges(t *testing.T, e *compute.Execution, gpu bool) {
	ctx := context.Background()
	ops := vector.Complex128()
	min := math.SmallestNonzeroFloat64
	tiny, _ := blasTestVector(t, e, gpu, []complex128{complex(min, min), complex(min, min)})
	got, err := ops.Norm2(ctx, e, tiny)
	check(t, err)
	if got != 2*min {
		t.Fatalf("complex subnormal norm: got %.17g, want %.17g", got, 2*min)
	}
	x, read := blasTestVector(t, e, gpu, []complex128{complex(math.Inf(1), 2), complex(3, math.NaN())})
	check(t, ops.ScaleReal(ctx, e, x, 2))
	values := read()
	if !math.IsInf(real(values[0]), 1) || imag(values[0]) != 4 || real(values[1]) != 6 || !math.IsNaN(imag(values[1])) {
		t.Fatalf("real scaling contaminated another component: %v", values)
	}
	n, err := ops.Norm2(ctx, e, x)
	check(t, err)
	if !math.IsNaN(n) {
		t.Fatalf("NaN must take precedence over infinity, got %v", n)
	}
	a := make([]complex128, 1025)
	a[42], a[1024] = 3+2i, 2+3i
	v, _ := blasTestVector(t, e, gpu, a)
	i, err := ops.IAMAX(ctx, e, v)
	check(t, err)
	if i != 42 {
		t.Fatalf("IAMAX must select first tie, got %d", i)
	}
	a[40], a[1010] = complex(math.NaN(), 0), complex(0, math.NaN())
	v, _ = blasTestVector(t, e, gpu, a)
	i, err = ops.IAMAX(ctx, e, v)
	check(t, err)
	if i != 40 {
		t.Fatalf("IAMAX must select first NaN, got %d", i)
	}
}
