package cuda

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/scan"
	"go-toolkit/compute/ops/sorting"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
	"math/cmplx"
	"os"
	"sort"
	"testing"
)

func TestArrayPrimitivesBackends(t *testing.T) {
	c := context.Background()
	run := func(t *testing.T, e *compute.Execution, gpu bool) {
		t.Run("real32", func(t *testing.T) { exerciseRealArray(t, e, gpu, elementwise.Float32(), reduction.Float32()) })
		t.Run("real64", func(t *testing.T) { exerciseRealArray(t, e, gpu, elementwise.Float64(), reduction.Float64()) })
		t.Run("complex64", func(t *testing.T) {
			exerciseComplexArray(t, e, gpu, elementwise.Complex64(), reduction.Complex64(), scan.Complex64())
		})
		t.Run("complex128", func(t *testing.T) {
			exerciseComplexArray(t, e, gpu, elementwise.Complex128(), reduction.Complex128(), scan.Complex128())
		})
		t.Run("scan", func(t *testing.T) { exerciseScans(t, e, gpu) })
		t.Run("sort", func(t *testing.T) {
			exerciseSort(t, e, gpu, sorting.Float32(), []float32{2, -1, float32(math.NaN()), 0, 2, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())})
			exerciseSort(t, e, gpu, sorting.Float64(), []float64{2, -1, math.NaN(), 0, 2, math.Inf(1), math.Inf(-1), math.NaN()})
			exerciseSort(t, e, gpu, sorting.Int32(), []int32{3, -1, 0, 9, 3, -4})
			exerciseSort(t, e, gpu, sorting.Int64(), []int64{1 << 62, (1 << 62) + 1, -1, 0, -1})
			exerciseSort(t, e, gpu, sorting.Uint32(), []uint32{0xffffffff, 0, 4, 0, 8})
			exerciseSort(t, e, gpu, sorting.Uint64(), []uint64{1 << 63, (1 << 63) + 1, 0, 0xffffffffffffffff, 4})
		})
	}
	t.Run("CPU", func(t *testing.T) {
		rt, err := compute.New(c, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
		check(t, err)
		t.Cleanup(func() { check(t, rt.Close()) })
		ds, err := rt.Devices(c)
		check(t, err)
		d, err := rt.Open(c, ds[0].ID)
		check(t, err)
		e, err := rt.Execution(d)
		check(t, err)
		run(t, e, false)
	})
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
func arrayClose(t *testing.T, got, want float64, tol float64) {
	t.Helper()
	if math.IsNaN(want) {
		if math.IsNaN(got) {
			return
		}
	} else if got == want || !math.IsInf(want, 0) && !math.IsInf(got, 0) && math.Abs(got-want) <= tol*math.Max(1, math.Abs(want)) {
		return
	}
	t.Fatalf("got %g want %g", got, want)
}
func arrayEqual[T comparable](t *testing.T, got, want []T) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatal("length mismatch")
	}
	for i := range got {
		if got[i] != want[i] && !(got[i] != got[i] && want[i] != want[i]) {
			t.Fatalf("index %d: got %v want %v", i, got[i], want[i])
		}
	}
}
func exerciseRealArray[T elementwise.Real](t *testing.T, e *compute.Execution, gpu bool, o elementwise.Operations[T], r reduction.Operations[T]) {
	c := context.Background()
	s, err := e.NewStream(c)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	in := []T{0.25, 0.5, 0.75}
	x, _ := blasTestVector(t, e, gpu, in)
	d, read := blasTestVector(t, e, gpu, make([]T, 3))
	tol := 1e-11
	if view.DTypeOf[T]().Size() == 4 {
		tol = 2e-6
	}
	unary := []struct {
		name string
		fn   func(context.Context, *compute.Stream, view.Vector[T], view.Vector[T]) error
		ref  func(float64) float64
	}{
		{"Cbrt", o.CbrtAsync, func(x float64) float64 { return math.Cbrt(x) }},
		{"Rsqrt", o.RsqrtAsync, func(x float64) float64 { return 1 / math.Sqrt(x) }},
		{"Exp2", o.Exp2Async, func(x float64) float64 { return math.Exp2(x) }},
		{"Expm1", o.Expm1Async, func(x float64) float64 { return math.Expm1(x) }},
		{"Log2", o.Log2Async, func(x float64) float64 { return math.Log2(x) }},
		{"Log10", o.Log10Async, func(x float64) float64 { return math.Log10(x) }},
		{"Log1p", o.Log1pAsync, func(x float64) float64 { return math.Log1p(x) }},
		{"Sin", o.SinAsync, func(x float64) float64 { return math.Sin(x) }},
		{"Cos", o.CosAsync, func(x float64) float64 { return math.Cos(x) }},
		{"Tan", o.TanAsync, func(x float64) float64 { return math.Tan(x) }},
		{"Asin", o.AsinAsync, func(x float64) float64 { return math.Asin(x) }},
		{"Acos", o.AcosAsync, func(x float64) float64 { return math.Acos(x) }},
		{"Atan", o.AtanAsync, func(x float64) float64 { return math.Atan(x) }},
		{"Sinh", o.SinhAsync, func(x float64) float64 { return math.Sinh(x) }},
		{"Cosh", o.CoshAsync, func(x float64) float64 { return math.Cosh(x) }},
		{"Tanh", o.TanhAsync, func(x float64) float64 { return math.Tanh(x) }},
		{"Asinh", o.AsinhAsync, func(x float64) float64 { return math.Asinh(x) }},
		{"Atanh", o.AtanhAsync, func(x float64) float64 { return math.Atanh(x) }},
		{"Floor", o.FloorAsync, func(x float64) float64 { return math.Floor(x) }},
		{"Ceil", o.CeilAsync, func(x float64) float64 { return math.Ceil(x) }},
		{"Trunc", o.TruncAsync, func(x float64) float64 { return math.Trunc(x) }},
		{"Round", o.RoundAsync, func(x float64) float64 { return math.Round(x) }},
		{"RoundEven", o.RoundEvenAsync, func(x float64) float64 { return math.RoundToEven(x) }},
		{"Sign", o.SignAsync, func(x float64) float64 { return math.Copysign(1, x) }},
		{"Erf", o.ErfAsync, func(x float64) float64 { return math.Erf(x) }},
		{"Erfc", o.ErfcAsync, func(x float64) float64 { return math.Erfc(x) }},
		{"Gamma", o.GammaAsync, func(x float64) float64 { return math.Gamma(x) }},
		{"ReLU", o.ReLUAsync, func(x float64) float64 { return math.Max(0, x) }},
		{"Sigmoid", o.SigmoidAsync, func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }},
		{"Softplus", o.SoftplusAsync, func(x float64) float64 { return math.Log1p(math.Exp(x)) }},
		{"SiLU", o.SiLUAsync, func(x float64) float64 { return x / (1 + math.Exp(-x)) }}}
	for _, item := range unary {
		t.Run(item.name, func(t *testing.T) {
			check(t, item.fn(c, s, d, x))
			check(t, s.Synchronize(c))
			for i, v := range read() {
				arrayClose(t, float64(v), item.ref(float64(in[i])), tol)
			}
		})
	}
	a, _ := blasTestVector(t, e, gpu, []T{1, 2, 4})
	b, _ := blasTestVector(t, e, gpu, []T{2, 2, 3})
	check(t, o.Acosh(c, e, d, a))
	for i, v := range read() {
		arrayClose(t, float64(v), math.Acosh(float64([]T{1, 2, 4}[i])), tol)
	}
	binary := []struct {
		name string
		fn   func(context.Context, *compute.Stream, view.Vector[T], view.Vector[T], view.Vector[T]) error
		ref  func(float64, float64) float64
	}{
		{"Minimum", o.MinimumAsync, func(x, y float64) float64 { return math.Min(x, y) }},
		{"Maximum", o.MaximumAsync, func(x, y float64) float64 { return math.Max(x, y) }},
		{"Mod", o.ModAsync, func(x, y float64) float64 { return math.Mod(x, y) }},
		{"Remainder", o.RemainderAsync, func(x, y float64) float64 { return math.Remainder(x, y) }},
		{"Atan2", o.Atan2Async, func(x, y float64) float64 { return math.Atan2(x, y) }},
		{"Hypot", o.HypotAsync, func(x, y float64) float64 { return math.Hypot(x, y) }},
		{"PowVector", o.PowVectorAsync, func(x, y float64) float64 { return math.Pow(x, y) }},
		{"CopySign", o.CopySignAsync, func(x, y float64) float64 { return math.Copysign(x, y) }}}
	for _, item := range binary {
		t.Run(item.name, func(t *testing.T) {
			check(t, item.fn(c, s, d, a, b))
			check(t, s.Synchronize(c))
			for i, v := range read() {
				arrayClose(t, float64(v), item.ref(float64([]T{1, 2, 4}[i]), float64([]T{2, 2, 3}[i])), tol)
			}
		})
	}
	mask, mr := blasTestVector(t, e, gpu, make([]int32, 3))
	check(t, o.LessAsync(c, s, mask, a, b))
	check(t, o.WhereAsync(c, s, d, mask, a, b))
	check(t, s.Synchronize(c))
	arrayEqual(t, mr(), []int32{1, 0, 0})
	arrayEqual(t, read(), []T{1, 2, 3})
	check(t, o.AddAsync(c, s, d, a, b))
	check(t, s.Synchronize(c))
	arrayEqual(t, read(), []T{3, 4, 7})
	check(t, o.Neg(c, e, d, d))
	arrayEqual(t, read(), []T{-3, -4, -7})
	special, _ := blasTestVector(t, e, gpu, []T{T(math.NaN()), T(math.Inf(1)), 0})
	check(t, o.IsFinite(c, e, mask, special))
	arrayEqual(t, mr(), []int32{0, 0, 1})
	check(t, o.IsNaN(c, e, mask, special))
	arrayEqual(t, mr(), []int32{1, 0, 0})
	check(t, o.IsInf(c, e, mask, special))
	arrayEqual(t, mr(), []int32{0, 1, 0})
	other, _ := blasTestVector(t, e, gpu, []int32{-1, 2, 0})
	check(t, elementwise.Mask().And(c, e, mask, mask, other))
	arrayEqual(t, mr(), []int32{0, 1, 0})
	check(t, elementwise.Mask().Or(c, e, mask, mask, other))
	arrayEqual(t, mr(), []int32{1, 1, 0})
	check(t, elementwise.Mask().Xor(c, e, mask, mask, other))
	arrayEqual(t, mr(), []int32{0, 0, 0})
	check(t, elementwise.Mask().Not(c, e, mask, mask))
	arrayEqual(t, mr(), []int32{1, 1, 1})

	check(t, o.Equal(c, e, mask, a, b))
	arrayEqual(t, mr(), []int32{0, 1, 0})
	z, zr := blasTestVector(t, e, gpu, []T{0})
	w, wr := blasTestVector(t, e, gpu, []float64{0})
	idx, ir := blasTestVector(t, e, gpu, []int64{0})
	check(t, r.SumAsync(c, s, z, a))
	check(t, s.Synchronize(c))
	arrayEqual(t, zr(), []T{7})
	check(t, r.Product(c, e, z, a))
	arrayEqual(t, zr(), []T{8})
	check(t, r.Mean(c, e, z, a))
	arrayClose(t, float64(zr()[0]), 7./3, tol)
	check(t, r.Variance(c, e, w, a, 1))
	arrayClose(t, wr()[0], 7./3, tol)
	check(t, r.StdDev(c, e, w, a, 0))
	arrayClose(t, wr()[0], math.Sqrt(14./9), tol)
	check(t, r.RMS(c, e, w, a))
	arrayClose(t, wr()[0], math.Sqrt(7), tol)
	check(t, r.SumSquares(c, e, w, a))
	arrayClose(t, wr()[0], 21, tol)
	check(t, r.LogSumExp(c, e, w, a))
	arrayClose(t, wr()[0], math.Log(math.Exp(1)+math.Exp(2)+math.Exp(4)), tol)
	check(t, r.Max(c, e, z, idx, a))
	arrayEqual(t, zr(), []T{4})
	arrayEqual(t, ir(), []int64{2})
	check(t, r.Min(c, e, z, idx, special))
	if !math.IsNaN(float64(zr()[0])) || ir()[0] != 0 {
		t.Fatal("NaN extrema")
	}
	check(t, r.CountNonZero(c, e, idx, special))
	arrayEqual(t, ir(), []int64{2})
	check(t, r.All(c, e, idx, special))
	arrayEqual(t, ir(), []int64{0})
	check(t, r.Any(c, e, idx, special))
	arrayEqual(t, ir(), []int64{1})
	empty, _ := blasTestVector(t, e, gpu, []T{})
	check(t, r.Product(c, e, z, empty))
	arrayEqual(t, zr(), []T{1})
	check(t, r.Sum(c, e, z, empty))
	arrayEqual(t, zr(), []T{0})
	check(t, r.All(c, e, idx, empty))
	arrayEqual(t, ir(), []int64{1})
	if !errors.Is(r.Mean(c, e, z, empty), reduction.ErrEmpty) {
		t.Fatal("empty mean")
	}
}
func exerciseComplexArray[T interface{ complex64 | complex128 }](t *testing.T, e *compute.Execution, gpu bool, o elementwise.BasicOperations[T], r reduction.Operations[T], sc scan.Operations[T]) {
	c := context.Background()
	a, _ := blasTestVector(t, e, gpu, []T{1 + 2i, 2 - 1i, 1})
	b, _ := blasTestVector(t, e, gpu, []T{2, 1i, 3})
	d, dr := blasTestVector(t, e, gpu, make([]T, 3))
	check(t, o.Mul(c, e, d, a, b))
	arrayEqual(t, dr(), []T{2 + 4i, 1 + 2i, 3})
	check(t, o.Conj(c, e, d, a))
	arrayEqual(t, dr(), []T{1 - 2i, 2 + 1i, 1})
	w, wr := blasTestVector(t, e, gpu, make([]float64, 3))
	check(t, o.Magnitude(c, e, w, a))
	arrayClose(t, wr()[0], math.Sqrt(5), 1e-10)
	z, zr := blasTestVector(t, e, gpu, []T{0})
	check(t, r.Sum(c, e, z, a))
	arrayEqual(t, zr(), []T{4 + 1i})
	check(t, r.Product(c, e, z, a))
	arrayEqual(t, zr(), []T{4 + 3i})
	pair, pr := blasTestVector(t, e, gpu, make([]T, 2))
	check(t, r.DotPair(c, e, pair, a, b, a))
	arrayEqual(t, pr(), []T{6 + 6i, 1})

	check(t, r.Mean(c, e, z, a))
	if cmplx.Abs(complex128(zr()[0])-(4+1i)/3) > 1e-6 {
		t.Fatal("complex mean", zr())
	}
	stat, sr := blasTestVector(t, e, gpu, []float64{0})
	check(t, r.Variance(c, e, stat, a, 0))
	arrayClose(t, sr()[0], 16./9, 1e-10)
	check(t, sc.Prefix(c, e, d, a, scan.Options{Kind: scan.Product}))
	arrayEqual(t, dr(), []T{1 + 2i, 4 + 3i, 4 + 3i})
	if !errors.Is(sc.Prefix(c, e, d, a, scan.Options{Kind: scan.Min}), scan.ErrOptions) {
		t.Fatal("complex ordering accepted")
	}
}
func exerciseScans(t *testing.T, e *compute.Execution, gpu bool) {
	c := context.Background()
	s, err := e.NewStream(c)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	n := 777
	in := make([]int64, n)
	heads := make([]int32, n)
	for i := range in {
		in[i] = int64(i%13 - 6)
	}
	for _, p := range []int{1, 12, 255, 256, 257, 511, 720} {
		heads[p] = 1
	}
	x, _ := blasTestVector(t, e, gpu, in)
	d, dr := blasTestVector(t, e, gpu, make([]int64, n))
	h, _ := blasTestVector(t, e, gpu, heads)
	o := scan.Int64()
	for _, kind := range []scan.Kind{scan.Sum, scan.Product, scan.Min, scan.Max} {
		for _, mode := range []scan.Mode{scan.Inclusive, scan.Exclusive} {
			for _, seg := range []bool{false, true} {
				opts := scan.Options{Kind: kind, Mode: mode}
				id := int64(0)
				switch kind {
				case scan.Product:
					id = 1
				case scan.Min:
					id = math.MaxInt64
				case scan.Max:
					id = math.MinInt64
				}
				want := make([]int64, n)
				acc := id
				for i, v := range in {
					if seg && heads[i] != 0 {
						acc = id
					}
					if mode == scan.Exclusive {
						want[i] = acc
					}
					switch kind {
					case scan.Sum:
						acc += v
					case scan.Product:
						acc *= v
					case scan.Min:
						acc = min(acc, v)
					case scan.Max:
						acc = max(acc, v)
					}
					if mode == scan.Inclusive {
						want[i] = acc
					}
				}
				if seg {
					check(t, o.SegmentedAsync(c, s, d, x, h, opts))
				} else {
					check(t, o.PrefixAsync(c, s, d, x, opts))
				}
				check(t, s.Synchronize(c))
				arrayEqual(t, dr(), want)
			}
		}
	}
	big, br := blasTestVector(t, e, gpu, []int64{1 << 62, 1, 2})
	check(t, o.Prefix(c, e, big, big, scan.Options{}))
	arrayEqual(t, br(), []int64{1 << 62, (1 << 62) + 1, (1 << 62) + 3})
	f, fr := blasTestVector(t, e, gpu, []float64{3, math.NaN(), 1})
	check(t, scan.Float64().Prefix(c, e, f, f, scan.Options{Kind: scan.Min}))
	arrayEqual(t, fr(), []float64{3, math.NaN(), math.NaN()})
	i, ir := blasTestVector(t, e, gpu, []int32{1, 2, 3})
	check(t, scan.Int32().Prefix(c, e, i, i, scan.Options{}))
	arrayEqual(t, ir(), []int32{1, 3, 6})
	q, qr := blasTestVector(t, e, gpu, []float32{1, 2, 3})
	check(t, scan.Float32().Prefix(c, e, q, q, scan.Options{}))
	arrayEqual(t, qr(), []float32{1, 3, 6})
	ua, ur := blasTestVector(t, e, gpu, []uint64{1 << 63, 3, 7})
	check(t, scan.Uint64().Prefix(c, e, ua, ua, scan.Options{}))
	arrayEqual(t, ur(), []uint64{1 << 63, (1 << 63) + 3, (1 << 63) + 10})
	ub, ubr := blasTestVector(t, e, gpu, []uint32{7, 2, 9})
	check(t, scan.Uint32().Prefix(c, e, ub, ub, scan.Options{Kind: scan.Min, Mode: scan.Exclusive}))
	arrayEqual(t, ubr(), []uint32{math.MaxUint32, 7, 2})

}
func exerciseSort[T sorting.Ordered](t *testing.T, e *compute.Execution, gpu bool, o sorting.Operations[T], pattern []T) {
	c := context.Background()
	s, err := e.NewStream(c)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	n := 733
	input := make([]T, n)
	for i := range input {
		input[i] = pattern[(i*19+i/7)%len(pattern)]
	}
	x, xr := blasTestVector(t, e, gpu, input)
	d, dr := blasTestVector(t, e, gpu, make([]T, n))
	tmp, _ := blasTestVector(t, e, gpu, make([]T, n))
	idx, ir := blasTestVector(t, e, gpu, make([]int64, n))
	work, _ := blasTestVector(t, e, gpu, make([]int64, n))
	for _, order := range []sorting.Order{sorting.Ascending, sorting.Descending} {
		expected := make([]int64, n)
		for i := range expected {
			expected[i] = int64(i)
		}
		sort.SliceStable(expected, func(i, j int) bool {
			a, b := input[expected[i]], input[expected[j]]
			if a != a {
				return false
			}
			if b != b {
				return true
			}
			if order == sorting.Ascending {
				return a < b
			}
			return a > b
		})
		vals := make([]T, n)
		for i, p := range expected {
			vals[i] = input[p]
		}
		check(t, o.ArgsortAsync(c, s, idx, x, work, order))
		check(t, o.SortAsync(c, s, d, x, tmp, order))
		check(t, s.Synchronize(c))
		arrayEqual(t, ir(), expected)
		arrayEqual(t, dr(), vals)
		arrayEqual(t, xr(), input)
	}
	check(t, o.Sort(c, e, x, x, tmp, sorting.Ascending))
	got := xr()
	for i := 1; i < len(got); i++ {
		if got[i] == got[i] && (got[i-1] != got[i-1] || got[i] < got[i-1]) {
			t.Fatal("in-place sort failed")
		}
	}
	if !errors.Is(o.Sort(c, e, d, x, d, sorting.Ascending), vector.ErrAliasing) {
		t.Fatal("sort workspace alias accepted")
	}
}
