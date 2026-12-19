package cuda

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
	"os"
	"testing"
)

func TestFusedBackends(t *testing.T) {
	c := context.Background()
	run := func(t *testing.T, e *compute.Execution, gpu bool) {
		exerciseCombination(t, e, gpu, vector.Float32(), []float32{1, 2, -3}, float32(2))
		exerciseCombination(t, e, gpu, vector.Float64(), []float64{1, 2, -3}, float64(2))
		exerciseCombination(t, e, gpu, vector.Complex64(), []complex64{1 + 2i, 2 - 3i, -3i}, complex64(2+1i))
		exerciseCombination(t, e, gpu, vector.Complex128(), []complex128{1 + 2i, 2 - 3i, -3i}, complex128(2+1i))
		exerciseFinite(t, e, gpu, reduction.Float32(), float32(math.NaN()))
		exerciseFinite(t, e, gpu, reduction.Float64(), math.Inf(-1))
		exerciseFinite(t, e, gpu, reduction.Complex64(), complex(float32(1), float32(math.Inf(1))))
		exerciseFinite(t, e, gpu, reduction.Complex128(), complex(1, math.NaN()))
		exerciseWeighted(t, e, gpu, reduction.Float32())
		exerciseWeighted(t, e, gpu, reduction.Float64())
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
			t.Skip("no numerical PTX")
		}
		run(t, e, true)
	})
}

func exerciseCombination[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o vector.Operations[T], data []T, coeff T) {
	c := context.Background()
	x, _ := blasTestVector(t, e, gpu, data)
	d, read := blasTestVector(t, e, gpu, []T{0, 0, 0})
	xs := make([]view.Vector[T], vector.MaxCombinationTerms)
	cs := make([]T, len(xs))
	var gain T
	for i := range xs {
		xs[i] = x
		cs[i] = coeff
		gain += coeff
	}
	want := make([]T, len(data))
	for i, v := range data {
		want[i] = gain * v
	}
	check(t, o.LinearCombination(c, e, d, xs, cs))
	arrayEqual(t, read(), want)
	for n := 1; n <= len(xs); n++ {
		check(t, o.LinearCombination(c, e, d, xs[:n], cs[:n]))
		for i, v := range data {
			var total T
			for j := 0; j < n; j++ {
				total += coeff * v
			}
			want[i] = total
		}
		arrayEqual(t, read(), want)
	}
	p, err := o.PrepareLinearCombination(c, e, d, xs)
	check(t, err)
	for i := range cs {
		cs[i] = 0
	}
	cs[0] = 1
	check(t, p.Run(c, cs))
	arrayEqual(t, read(), data)
	// Prepared operations capture bindings and async coefficients, not data.
	s, err := e.NewStream(c)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	xs[0] = d
	cs[0] = 2
	check(t, p.Submit(c, s, cs))
	cs[0] = 3
	check(t, s.Synchronize(c))
	for i, v := range data {
		want[i] = 2 * v
	}
	arrayEqual(t, read(), want)
	check(t, o.LinearCombination(c, e, d, []view.Vector[T]{d, x}, []T{1, 1}))
	for i, v := range data {
		want[i] = 3 * v
	}
	arrayEqual(t, read(), want)
	check(t, o.LinearCombination(c, e, d, nil, nil))
	arrayEqual(t, read(), []T{0, 0, 0})
	x1, err := x.Slice(0, 2)
	check(t, err)
	x2, err := x.Slice(1, 3)
	check(t, err)
	if err := o.LinearCombination(c, e, x1, []view.Vector[T]{x2}, []T{1}); !errors.Is(err, vector.ErrAliasing) {
		t.Fatalf("alias error: %v", err)
	}
	if err := o.LinearCombination(c, e, d, xs, nil); !errors.Is(err, vector.ErrCombinationTerms) {
		t.Fatalf("term error: %v", err)
	}
	cancel, stop := context.WithCancel(c)
	stop()
	if err := p.Run(cancel, cs); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel: %v", err)
	}
}
func exerciseFinite[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o reduction.Operations[T], bad T) {
	c := context.Background()
	data := make([]T, 65539)
	for i := range data {
		data[i] = 1
	}
	x, _ := blasTestVector(t, e, gpu, data)
	good, err := o.AllFinite(c, e, x)
	check(t, err)
	if !good {
		t.Fatal("finite input")
	}
	p, err := o.PrepareAllFinite(c, e, x)
	check(t, err)
	good, err = p.Run(c)
	check(t, err)
	if !good {
		t.Fatal("prepared finite input")
	}
	data[len(data)-1] = bad
	y, _ := blasTestVector(t, e, gpu, data)
	good, err = o.AllFinite(c, e, y)
	check(t, err)
	if good {
		t.Fatal("nonfinite tail not detected")
	}
	empty, err := y.Slice(0, 0)
	check(t, err)
	good, err = o.AllFinite(c, e, empty)
	check(t, err)
	if !good {
		t.Fatal("empty finite identity")
	}
	d, read := blasTestVector(t, e, gpu, []int64{-1})
	check(t, o.AllFiniteInto(c, e, d, y))
	arrayEqual(t, read(), []int64{0})
	s, err := e.NewStream(c)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	check(t, o.AllFiniteAsync(c, s, d, x))
	check(t, s.Synchronize(c))
	arrayEqual(t, read(), []int64{1})
	check(t, o.AllFiniteAsync(c, s, d, y))
	check(t, s.Synchronize(c))
	arrayEqual(t, read(), []int64{0})
	// A zero coefficient must not inspect a nonfinite input.
	dst, readDst := blasTestVector(t, e, gpu, make([]T, len(data)))
	check(t, vector.For[T]().LinearCombination(c, e, dst, []view.Vector[T]{y, x}, []T{0, 1}))
	for _, v := range readDst() {
		if v != 1 {
			t.Fatal("zero coefficient read input")
		}
	}
	// Checked combinations validate the computed values, not unused inputs.
	flag, readFlag := blasTestVector(t, e, gpu, []int64{1})
	ops := vector.For[T]()
	check(t, ops.LinearCombinationCheckedAsync(c, s, flag, dst, []view.Vector[T]{y, x}, []T{0, 1}))
	check(t, s.Synchronize(c))
	arrayEqual(t, readFlag(), []int64{1})
	// A nonfinite tail in a multi-block launch clears the sticky flag.
	check(t, ops.LinearCombinationCheckedAsync(c, s, flag, dst, []view.Vector[T]{y}, []T{1}))
	check(t, ops.LinearCombinationCheckedAsync(c, s, flag, dst, []view.Vector[T]{x}, []T{1}))
	check(t, s.Synchronize(c))
	arrayEqual(t, readFlag(), []int64{0})
	// Exact aliases and negative strides must retain the ordinary operation's semantics.
	reversed, err := x.Reverse()
	check(t, err)
	check(t, ops.LinearCombinationCheckedAsync(c, s, flag, reversed, []view.Vector[T]{reversed}, []T{2}))
	check(t, s.Synchronize(c))
	arrayEqual(t, readFlag(), []int64{0})
	emptyDest, err := dst.Slice(0, 0)
	check(t, err)
	check(t, ops.LinearCombinationCheckedAsync(c, s, flag, emptyDest, nil, nil))
	check(t, s.Synchronize(c))
	arrayEqual(t, readFlag(), []int64{0})
}
func exerciseWeighted[T realNumber](t *testing.T, e *compute.Execution, gpu bool, o reduction.Operations[T]) {
	c := context.Background()
	const n = 1027
	aData, bData, rData, tData := make([]T, n), make([]T, n), make([]T, n), make([]T, n)
	for i := range aData {
		aData[i] = 4
		bData[i] = -5
		rData[i] = 1
		tData[i] = 2
	}
	rData[n-1] = 14
	a, _ := blasTestVector(t, e, gpu, aData)
	b, _ := blasTestVector(t, e, gpu, bData)
	r, _ := blasTestVector(t, e, gpu, rData)
	tol, _ := blasTestVector(t, e, gpu, tData)
	q, err := o.WeightedErrorNorm(c, e, a, b, r, tol, 1)
	check(t, err)
	arrayClose(t, q, 2, 1e-14)
	d, read := blasTestVector(t, e, gpu, []float64{-1})
	check(t, o.WeightedErrorNormInto(c, e, d, a, b, r, tol, 1))
	arrayClose(t, read()[0], 2, 1e-14)
	s, err := e.NewStream(c)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	check(t, o.WeightedErrorNormAsync(c, s, d, a, b, r, tol, 1))
	check(t, s.Synchronize(c))
	arrayClose(t, read()[0], 2, 1e-14)
	tData[n-1] = -1
	bad, _ := blasTestVector(t, e, gpu, tData)
	q, err = o.WeightedErrorNorm(c, e, a, b, r, bad, 1)
	check(t, err)
	if !math.IsInf(q, 1) {
		t.Fatalf("invalid tolerance %v", q)
	}
	_, err = o.WeightedErrorNorm(c, e, a, b, r, tol, math.NaN())
	if !errors.Is(err, reduction.ErrTolerance) {
		t.Fatalf("bad rtol: %v", err)
	}
	ea, err := a.Slice(0, 0)
	check(t, err)
	q, err = o.WeightedErrorNorm(c, e, ea, ea, ea, ea, 0)
	check(t, err)
	if q != 0 {
		t.Fatal("empty norm")
	}
}
