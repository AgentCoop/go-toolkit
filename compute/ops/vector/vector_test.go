package vector_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"go-toolkit/lang/funcopt"
)

var ctx = context.Background()
var cpuID = device.ID{Kind: device.KindCPU, Driver: "go"}

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}
func check(t testing.TB, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("error = %v, want %v", err, want)
	}
}
func runtimeWith(t testing.TB, providers ...backend.KernelProvider) (*compute.Runtime, *compute.Device, *compute.Execution) {
	t.Helper()
	opts := []funcopt.Option[compute.Options]{compute.Options{}.WithBackend(cpu.New())}
	for _, p := range providers {
		opts = append(opts, compute.Options{}.WithKernels(p))
	}
	r, err := compute.New(ctx, opts...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	d := must(r.Open(ctx, cpuID))
	return r, d, must(r.Execution(d))
}
func near(t *testing.T, got, want float64) {
	t.Helper()
	if math.IsNaN(got) || math.Abs(got-want) > math.Abs(want)*2e-15 {
		t.Fatalf("got %g, want %g", got, want)
	}
}

// Check every registered operation for all four scalar types with exact small
// dot/mutation results and real-valued norm references.
func suite[T vector.Number](t *testing.T, o vector.Operations[T], xData, yData []T, dot, conj T, n1, n2, nInf float64) {
	t.Helper()
	_, d, e := runtimeWith(t, cpu.Kernels())
	x := must(view.NewVector(d, slices.Clone(xData)))
	y := must(view.NewVector(d, slices.Clone(yData)))
	if got := must(o.Dot(ctx, e, x, y)); got != dot {
		t.Fatalf("dot = %v, want %v", got, dot)
	}
	if got := must(o.DotConj(ctx, e, x, y)); got != conj {
		t.Fatalf("dotconj = %v, want %v", got, conj)
	}
	near(t, must(o.Norm1(ctx, e, x)), n1)
	near(t, must(o.Norm2(ctx, e, x)), n2)
	near(t, must(o.NormInf(ctx, e, x)), nInf)
	check(t, o.AXPY(ctx, e, y, x, T(2)), nil)
	check(t, o.Scale(ctx, e, y, T(2)), nil)
	z := must(view.NewVector(d, make([]T, len(yData))))
	check(t, o.Copy(ctx, e, z, y), nil)
	for i := range yData {
		want := T(2) * (yData[i] + T(2)*xData[i])
		if got := z.At(i); got != want {
			t.Fatalf("result[%d] = %v, want %v", i, got, want)
		}
		if x.At(i) != xData[i] {
			t.Fatal("input modified")
		}
	}
}

func TestAllScalarSuites(t *testing.T) {
	t.Run("float32", func(t *testing.T) { suite(t, vector.Float32(), []float32{3, 4}, []float32{1, 2}, 11, 11, 7, 5, 4) })
	t.Run("float64", func(t *testing.T) { suite(t, vector.Float64(), []float64{3, 4}, []float64{1, 2}, 11, 11, 7, 5, 4) })
	t.Run("complex64", func(t *testing.T) {
		suite(t, vector.Complex64(), []complex64{1 + 2i, 3 - 4i}, []complex64{2 - 1i, 1 + 2i}, 15+5i, -5+5i, math.Sqrt(5)+5, math.Sqrt(30), 5)
	})
	t.Run("complex128", func(t *testing.T) {
		suite(t, vector.Complex128(), []complex128{1 + 2i, 3 - 4i}, []complex128{2 - 1i, 1 + 2i}, 15+5i, -5+5i, math.Sqrt(5)+5, math.Sqrt(30), 5)
	})
}

func TestStridedBroadcastAndConvenience(t *testing.T) {
	_, d, e := runtimeWith(t, cpu.Kernels())
	backing := []float64{10, 99, 20, 99, 30, 99}
	y := must(view.NewStridedVector(d, backing, 0, 3, 2))
	x := must(must(view.NewVector(d, []float64{1, 2, 3})).Reverse())
	check(t, vector.AXPY64(ctx, e, y, x, 2), nil)
	if !slices.Equal(backing, []float64{16, 99, 24, 99, 32, 99}) {
		t.Fatalf("strided axpy = %v", backing)
	}
	if got := must(vector.Dot64(ctx, e, x, y)); got != 128 {
		t.Fatalf("strided dot = %v", got)
	}
	check(t, vector.Scale64(ctx, e, y, 0.5), nil)
	broadcast := must(view.NewStridedVector(d, []float64{2}, 0, 3, 0))
	check(t, vector.AXPY64(ctx, e, y, broadcast, 1), nil)
	if !slices.Equal(backing, []float64{10, 99, 14, 99, 18, 99}) {
		t.Fatalf("broadcast axpy = %v", backing)
	}
	if got := must(vector.Dot64(ctx, e, broadcast, broadcast)); got != 12 {
		t.Fatalf("broadcast dot = %v", got)
	}
	near(t, must(vector.Norm64(ctx, e, broadcast)), math.Sqrt(12))
	dstData := []float64{0, 55, 0, 55, 0}
	dst := must(view.NewStridedVector(d, dstData, 4, 3, -2))
	check(t, vector.Copy64(ctx, e, dst, y), nil)
	if !slices.Equal(dstData, []float64{18, 55, 14, 55, 10}) {
		t.Fatalf("strided copy = %v", dstData)
	}
	// Hermitian strided complex dot checks conjugation on the first input.
	a := must(must(view.NewVector(d, []complex128{1 + 2i, 3 - 4i})).Reverse())
	b := must(view.NewVector(d, []complex128{1 + 2i, 2 - 1i}))
	if got := must(vector.Complex128().DotConj(ctx, e, a, b)); got != -5+5i {
		t.Fatalf("strided complex dotconj = %v", got)
	}
}

func TestEmptyAndAlias(t *testing.T) {
	_, d, e := runtimeWith(t, cpu.Kernels())
	empty := must(view.NewVector(d, []float64(nil)))
	check(t, vector.AXPY64(ctx, e, empty, empty, 2), nil)
	check(t, vector.Scale64(ctx, e, empty, 2), nil)
	check(t, vector.Copy64(ctx, e, empty, empty), nil)
	if must(vector.Dot64(ctx, e, empty, empty)) != 0 || must(vector.Float64().DotConj(ctx, e, empty, empty)) != 0 ||
		must(vector.Norm64(ctx, e, empty)) != 0 || must(vector.Float64().Norm1(ctx, e, empty)) != 0 ||
		must(vector.Float64().NormInf(ctx, e, empty)) != 0 {
		t.Fatal("nonzero empty reduction")
	}
	backing := []float64{1, 2, 3}
	v := must(view.NewVector(d, backing))
	check(t, vector.AXPY64(ctx, e, v, v, 2), nil)
	check(t, vector.Copy64(ctx, e, v, v), nil)
	if !slices.Equal(backing, []float64{3, 6, 9}) {
		t.Fatalf("exact alias result = %v", backing)
	}
	a := must(v.Slice(0, 2))
	b := must(v.Slice(1, 3))
	check(t, vector.AXPY64(ctx, e, a, b, 1), vector.ErrAliasing)
	check(t, vector.Copy64(ctx, e, a, b), vector.ErrAliasing)
	if !slices.Equal(backing, []float64{3, 6, 9}) {
		t.Fatal("partial alias modified storage")
	}
	out := must(view.NewStridedVector(d, []float64{7}, 0, 3, 0))
	check(t, vector.Scale64(ctx, e, out, 2), vector.ErrOverlappingOutput)
	check(t, vector.AXPY64(ctx, e, out, v, 2), vector.ErrOverlappingOutput)
	check(t, vector.Copy64(ctx, e, out, v), vector.ErrOverlappingOutput)
	if out.At(0) != 7 {
		t.Fatal("overlapping output modified")
	}
	if got := must(vector.Dot64(ctx, e, a, b)); got != 72 {
		t.Fatalf("read-only overlap dot=%v", got)
	}
}

func TestStableNormsAndNonfinite(t *testing.T) {
	_, d, e := runtimeWith(t, cpu.Kernels())
	for _, a := range []float64{1e308, 1e-300} {
		v := must(view.NewVector(d, []float64{a, a}))
		near(t, must(vector.Norm64(ctx, e, v)), math.Hypot(a, a))
	}
	tiny := math.SmallestNonzeroFloat64
	z := must(view.NewVector(d, []complex128{complex(tiny, tiny), complex(tiny, tiny)}))
	if got := must(vector.Complex128().Norm2(ctx, e, z)); got != 2*tiny {
		t.Fatalf("complex subnormal norm = %g, want %g", got, 2*tiny)
	}
	c := must(view.NewVector(d, []complex128{complex(1e308, 1e308)}))
	near(t, must(vector.Complex128().Norm2(ctx, e, c)), math.Hypot(1e308, 1e308))

	o := vector.Float64()
	inf := must(view.NewVector(d, []float64{3, math.Inf(-1), 4}))
	nan := must(view.NewVector(d, []float64{math.Inf(1), math.NaN()}))
	zeros := must(view.NewVector(d, []float64{0, math.Copysign(0, -1)}))
	for _, f := range []func(context.Context, *compute.Execution, view.Vector[float64]) (float64, error){o.Norm1, o.Norm2, o.NormInf} {
		if !math.IsInf(must(f(ctx, e, inf)), 1) {
			t.Fatal("norm did not propagate Inf")
		}
		if !math.IsNaN(must(f(ctx, e, nan))) {
			t.Fatal("norm must propagate NaN even with Inf")
		}
		if got := must(f(ctx, e, zeros)); got != 0 || math.Signbit(got) {
			t.Fatalf("zero norm = %v", got)
		}
	}
	cn := must(view.NewVector(d, []complex128{complex(math.Inf(1), math.NaN())}))
	co := vector.Complex128()
	for _, f := range []func(context.Context, *compute.Execution, view.Vector[complex128]) (float64, error){co.Norm1, co.Norm2, co.NormInf} {
		if !math.IsNaN(must(f(ctx, e, cn))) {
			t.Fatal("complex norm must give NaN precedence")
		}
	}
	// The zero coefficient follows floating-point arithmetic rather than a
	// BLAS shortcut that would silently skip 0*Inf.
	y := must(view.NewVector(d, []float64{4}))
	x := must(view.NewVector(d, []float64{math.Inf(1)}))
	check(t, vector.AXPY64(ctx, e, y, x, 0), nil)
	if !math.IsNaN(y.At(0)) {
		t.Fatal("AXPY zero shortcut changed IEEE behavior")
	}
	check(t, vector.Scale64(ctx, e, x, 0), nil)
	if !math.IsNaN(x.At(0)) {
		t.Fatal("scale zero shortcut changed IEEE behavior")
	}
}

func TestValidationAndMissingKernels(t *testing.T) {
	rt, d, e := runtimeWith(t, cpu.Kernels())
	a := must(view.NewVector(d, []float64{1, 2}))
	b := must(view.NewVector(d, []float64{1}))
	check(t, vector.AXPY64(ctx, e, a, b, 2), vector.ErrLengthMismatch)
	check(t, vector.Copy64(ctx, e, a, b), vector.ErrLengthMismatch)
	_, err := vector.Dot64(ctx, e, a, b)
	check(t, err, vector.ErrLengthMismatch)
	var zero view.Vector[float64]
	check(t, vector.Scale64(ctx, e, zero, 2), view.ErrInvalidView)
	check(t, vector.Scale64(ctx, nil, a, 2), compute.ErrInvalidExecution)
	check(t, vector.Scale64(nil, e, a, 2), compute.ErrInvalidContext)
	c, cancel := context.WithCancel(ctx)
	cancel()
	check(t, vector.Scale64(c, e, a, 2), context.Canceled)
	otherD := must(rt.Open(ctx, cpuID))
	other := must(view.NewVector(otherD, []float64{1, 2}))
	check(t, vector.Copy64(ctx, e, a, other), view.ErrDeviceMismatch)
	if a.At(0) != 1 || a.At(1) != 2 {
		t.Fatal("invalid call mutated vector")
	}
	check(t, rt.Close(), nil)
	check(t, vector.Scale64(ctx, e, a, 2), compute.ErrClosed)
	_, d2, e2 := runtimeWith(t) // no implicit CPU kernels
	v := must(view.NewVector(d2, []float64{5}))
	check(t, vector.Scale64(ctx, e2, v, 2), dispatch.ErrUnsupportedKernel)
	if v.At(0) != 5 {
		t.Fatal("missing kernel changed vector")
	}
}

func TestHigherPriorityKernelNoRetry(t *testing.T) {
	op := vector.Float64().AXPYOp
	key := dispatch.Key{Device: device.KindCPU, DType: descriptor.Float64, Layout: descriptor.Strided}
	want := errors.New("kernel failed after writes")
	p := backend.KernelProviderFunc(func(r *dispatch.Registry) error {
		return dispatch.Register(r, op, key, dispatch.Candidate[vector.AXPYKernel[float64]]{
			ID: "custom", Driver: "go", Priority: 10, Supports: func(q dispatch.Request) bool { return q.Operands[0].Shape[0] == 2 },
			Kernel: func(_ context.Context, _ compute.KernelContext, y, x view.Vector[float64], alpha float64) error {
				y.Set(0, 99)
				return want
			},
		})
	})
	_, d, e := runtimeWith(t, cpu.Kernels(), p)
	y := must(view.NewVector(d, []float64{1, 2}))
	x := must(view.NewVector(d, []float64{3, 4}))
	check(t, vector.AXPY64(ctx, e, y, x, 2), want)
	if y.At(0) != 99 || y.At(1) != 2 {
		t.Fatal("failed kernel was retried or rolled back")
	}
	y1 := must(view.NewVector(d, []float64{1}))
	x1 := must(view.NewVector(d, []float64{3}))
	check(t, vector.AXPY64(ctx, e, y1, x1, 2), nil)
	if y1.At(0) != 7 {
		t.Fatal("incompatible custom kernel did not fall back at resolution")
	}
}

func BenchmarkAXPY64(b *testing.B) {
	for _, n := range []int{16, 1024, 65536} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			_, d, e := runtimeWith(b, cpu.Kernels())
			xData, yData := make([]float64, n), make([]float64, n)
			for i := range xData {
				xData[i] = 1
			}
			x, y := must(view.NewVector(d, xData)), must(view.NewVector(d, yData))
			b.ReportAllocs()
			b.SetBytes(int64(n) * 24)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := vector.AXPY64(ctx, e, y, x, 0.1); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
