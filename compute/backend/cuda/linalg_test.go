package cuda

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/view"
	"testing"
)

func TestDenseBackends(t *testing.T) {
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
	t.Run("CPU", func(t *testing.T) { exerciseDense(t, e, linalg.Float64(), false) })
	t.Run("CUDA", func(t *testing.T) {
		_, e, _ := setupNativeCUDA(t)
		t.Run("FP32", func(t *testing.T) { exerciseDense(t, e, linalg.Float32(), true) })
		t.Run("FP64", func(t *testing.T) { exerciseDense(t, e, linalg.Float64(), true) })
	})
}
func exerciseDense[T realNumber](t *testing.T, e *compute.Execution, o linalg.Operations[T], gpu bool) {
	ctx := context.Background()
	makeV := func(data []T) (view.Vector[T], []T) {
		if !gpu {
			v, err := view.NewVector(e.Device(), data)
			check(t, err)
			return v, data
		}
		b, v := allocVector[T](t, e, len(data))
		t.Cleanup(func() { check(t, b.Close()) })
		check(t, transfer.Upload(ctx, v, data))
		return v, data
	}
	matrix := func(v view.Vector[T], rows, cols int) view.Matrix[T] {
		d, err := v.Dense().Reshape([]int{rows, cols})
		check(t, err)
		m, err := d.AsMatrix()
		check(t, err)
		return m
	}
	compare := func(v view.Vector[T], data, want []T) {
		t.Helper()
		if gpu {
			check(t, transfer.Download(ctx, data, v))
		}
		assertHardwareVector(t, data, want, "dense")
	}
	av, ad := makeV([]T{1, 2, 3, 4, 5, 6})
	a := matrix(av, 2, 3)
	x, _ := makeV([]T{2, 3, 4})
	y, yd := makeV([]T{1, 2})
	check(t, o.GEMV(ctx, e, y, a, x, 2, 1))
	compare(y, yd, []T{41, 96})
	// Transposed matrix and native stream.
	z, zd := makeV([]T{0, 0, 0})
	s, err := e.NewStream(ctx)
	check(t, err)
	defer s.Close()
	check(t, o.GEMVAsync(ctx, s, z, a.Transpose(), y, 1, 0))
	check(t, s.Synchronize(ctx))
	compare(z, zd, []T{425, 562, 699})
	bv, _ := makeV([]T{1, 2, 3, 4, 5, 6})
	b := matrix(bv, 3, 2)
	cv, cd := makeV([]T{1, 1, 1, 1})
	c := matrix(cv, 2, 2)
	check(t, o.GEMM(ctx, e, c, a, b, 1, 1))
	compare(cv, cd, []T{23, 29, 50, 65})
	// A += y*x transpose.
	check(t, o.GERAsync(ctx, s, a, y, x, 1))
	check(t, s.Synchronize(ctx))
	compare(av, ad, []T{83, 125, 167, 196, 293, 390})
}

func TestCPUTriangular(t *testing.T) {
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
	a, err := view.NewMatrix(d, []float64{2, 0, 3, 4}, 2, 2)
	check(t, err)
	data := []float64{2, 11}
	x, err := view.NewVector(d, data)
	check(t, err)
	o := linalg.Float64()
	check(t, o.TRSV(ctx, e, x, a, linalg.Lower, false))
	assertHardwareVector(t, data, []float64{1, 2}, "trsv")
	rhs := []float64{2, 4, 11, 14}
	b, err := view.NewMatrix(d, rhs, 2, 2)
	check(t, err)
	s, err := e.NewStream(ctx)
	check(t, err)
	defer s.Close()
	check(t, o.TRSMAsync(ctx, s, b, a, linalg.Lower, false))
	check(t, s.Synchronize(ctx))
	assertHardwareVector(t, rhs, []float64{1, 2, 2, 2}, "trsm")
	a.Set(1, 1, 0)
	data[0], data[1] = 2, 11
	if err := o.TRSV(ctx, e, x, a, linalg.Lower, false); !errors.Is(err, linalg.ErrSingular) {
		t.Fatal(err)
	}
	assertHardwareVector(t, data, []float64{2, 11}, "singular must not modify")
}

func TestCUDATriangular(t *testing.T) {
	_, e, _ := setupNativeCUDA(t)
	ctx := context.Background()
	ab, av := allocVector[float64](t, e, 4)
	defer ab.Close()
	check(t, transfer.Upload(ctx, av, []float64{2, 0, 3, 4}))
	a, err := view.NewBufferMatrix[float64](ab, 2, 2)
	check(t, err)
	xb, x := allocVector[float64](t, e, 2)
	defer xb.Close()
	check(t, transfer.Upload(ctx, x, []float64{2, 11}))
	o := linalg.Float64()
	check(t, o.TRSV(ctx, e, x, a, linalg.Lower, false))
	got := make([]float64, 2)
	check(t, transfer.Download(ctx, got, x))
	assertHardwareVector(t, got, []float64{1, 2}, "cuda trsv")
	rb, rv := allocVector[float64](t, e, 4)
	defer rb.Close()
	rhs, err := view.NewBufferMatrix[float64](rb, 2, 2)
	check(t, err)
	check(t, transfer.Upload(ctx, rv, []float64{2, 4, 11, 14}))
	s, err := e.NewStream(ctx)
	check(t, err)
	defer s.Close()
	check(t, o.TRSMAsync(ctx, s, rhs, a, linalg.Lower, false))
	check(t, s.Synchronize(ctx))
	res := make([]float64, 4)
	check(t, transfer.Download(ctx, res, rv))
	assertHardwareVector(t, res, []float64{1, 2, 2, 2}, "cuda trsm")
	check(t, transfer.Upload(ctx, av, []float64{2, 0, 3, 0}))
	check(t, transfer.Upload(ctx, x, []float64{2, 11}))
	if err := o.TRSV(ctx, e, x, a, linalg.Lower, false); !errors.Is(err, linalg.ErrSingular) {
		t.Fatalf("sync singular %v", err)
	}
	check(t, o.TRSVAsync(ctx, s, x, a, linalg.Lower, false))
	if err := s.Synchronize(ctx); !errors.Is(err, linalg.ErrSingular) {
		t.Fatalf("async singular %v", err)
	}
	check(t, transfer.Download(ctx, got, x))
	assertHardwareVector(t, got, []float64{2, 11}, "singular unchanged")
}
