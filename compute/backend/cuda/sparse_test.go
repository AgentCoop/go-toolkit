package cuda

import (
	"context"
	"os"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/view"
)

func TestSparseBackends(t *testing.T) {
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
	t.Run("CPU", func(t *testing.T) { exerciseSparse(t, e, sparse.Float64(), false) })
	t.Run("CUDA", func(t *testing.T) {
		_, e, _ := setupCUDA(t, New(), os.Getenv("CUDA_REQUIRE_GPU") == "1")
		t.Run("FP32", func(t *testing.T) { exerciseSparse(t, e, sparse.Float32(), true) })
		t.Run("FP64", func(t *testing.T) { exerciseSparse(t, e, sparse.Float64(), true) })
	})
}
func exerciseSparse[T realNumber](t *testing.T, e *compute.Execution, o sparse.Operations[T], gpu bool) {
	ctx := context.Background()
	offsets := []int32{0, 2, 2, 4}
	indices := []int32{0, 2, 1, 2}
	values := []T{1, 2, 3, 4}
	var a sparse.CSRMatrix[T]
	if gpu {
		v, err := sparse.NewDeviceCSR(ctx, e, 3, 3, offsets, indices, values)
		check(t, err)
		defer v.Close()
		a = v
	} else {
		v, err := view.NewCSR(e.Device(), 3, 3, offsets, indices, values)
		check(t, err)
		h, err := sparse.Host(v)
		check(t, err)
		a = h
	}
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
		assertHardwareVector(t, data, want, "sparse")
	}
	x, _ := makeV([]T{1, 2, 3})
	y, yd := makeV([]T{1, 1, 1})
	check(t, o.SpMV(ctx, e, y, a, x, 2, 1))
	compare(y, yd, []T{15, 1, 37})
	xv, _ := makeV([]T{1, 2, 3, 4, 5, 6})
	yv, ydata := makeV([]T{1, 1, 1, 1, 1, 1})
	mx, my := matrix(xv, 3, 2), matrix(yv, 3, 2)
	s, err := e.NewStream(ctx)
	check(t, err)
	defer s.Close()
	check(t, o.SpMMAsync(ctx, s, my, a, mx, 1, 0))
	check(t, s.Synchronize(ctx))
	compare(yv, ydata, []T{11, 14, 0, 0, 29, 36})
}
