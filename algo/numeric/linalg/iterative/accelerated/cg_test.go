package accelerated

import (
	"context"
	"errors"
	"go-toolkit/algo/numeric/linalg/iterative"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/backend/cuda"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/view"
	"math"
	"math/cmplx"
	"os"
	"testing"
)

func execution(t testing.TB, gpu bool) *compute.Execution {
	t.Helper()
	ctx := context.Background()
	var rt *compute.Runtime
	var err error
	if gpu {
		rt, err = compute.New(ctx, compute.Options{}.WithBackend(cuda.New()), compute.Options{}.WithKernels(cuda.Kernels()))
	} else {
		rt, err = compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := rt.Close(); err != nil {
			t.Error(err)
		}
	})
	ds, err := rt.Devices(ctx)
	if gpu && (errors.Is(err, backend.ErrUnavailable) || err == nil && len(ds) == 0) {
		if os.Getenv("CUDA_REQUIRE_GPU") == "1" {
			t.Fatal("CUDA required", err)
		}
		t.Skipf("CUDA unavailable: %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range ds {
		if gpu && !d.HasFeature(device.Feature("cuda.numerical_ptx8.8")) {
			continue
		}
		opened, err := rt.Open(ctx, d.ID)
		if err != nil {
			t.Fatal(err)
		}
		e, err := rt.Execution(opened)
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	if gpu && os.Getenv("CUDA_REQUIRE_NUMERICAL_PTX") != "1" {
		t.Skip("CUDA numerical PTX unavailable")
	}
	t.Fatal("no eligible device")
	return nil
}
func resident[T Scalar](t testing.TB, e *compute.Execution, data []T) view.Vector[T] {
	t.Helper()
	ctx := context.Background()
	if e.Device().ID().Kind == device.KindCPU {
		v, err := view.NewVector(e.Device(), data)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	b, err := e.Allocate(ctx, len(data)*view.DTypeOf[T]().Size())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := b.Close(); err != nil {
			t.Error(err)
		}
	})
	v, err := view.NewBufferVector[T](b, len(data))
	if err != nil {
		t.Fatal(err)
	}
	if err := transfer.Upload(ctx, v, data); err != nil {
		t.Fatal(err)
	}
	return v
}
func read[T Scalar](t testing.TB, v view.Vector[T]) []T {
	t.Helper()
	x := make([]T, v.Len())
	if v.Buffer() != nil {
		if err := transfer.Download(context.Background(), x, v); err != nil {
			t.Fatal(err)
		}
	} else {
		for i := range x {
			x[i] = v.At(i)
		}
	}
	return x
}
func TestResidentCG(t *testing.T) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := execution(t, gpu)
			ctx := context.Background()
			t.Run("SparseReal", func(t *testing.T) {
				values := []float64{4, -1, -1, 5, 1, 1, 6}
				offsets := []int32{0, 2, 5, 7}
				cols := []int32{0, 1, 0, 1, 2, 1, 2}
				var a sparse.CSRMatrix[float64]
				if gpu {
					d, err := sparse.NewDeviceCSR(ctx, e, 3, 3, offsets, cols, values)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(func() {
						if err := d.Close(); err != nil {
							t.Error(err)
						}
					})
					a = d
				} else {
					v, err := view.NewCSR(e.Device(), 3, 3, offsets, cols, values)
					if err != nil {
						t.Fatal(err)
					}
					s, err := sparse.Host(v)
					if err != nil {
						t.Fatal(err)
					}
					a = s
				}
				op, err := CSR(a)
				if err != nil {
					t.Fatal(err)
				}
				pre, err := Jacobi(resident(t, e, []float64{4, 5, 6}))
				if err != nil {
					t.Fatal(err)
				}
				w, err := NewCGWorkspace[float64](ctx, e, 3)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() {
					if err := w.Close(); err != nil {
						t.Error(err)
					}
				})
				for _, want := range [][]float64{{1, 2, 3}, {-2, 1, 4}} {
					v := resident(t, e, want)
					b := resident(t, e, make([]float64, 3))
					if err := op.Apply(ctx, e, b, v); err != nil {
						t.Fatal(err)
					}
					original := read(t, b)
					x := resident(t, e, []float64{.1, .2, .3})
					stats, err := w.Solve(ctx, op, x, b, Options[float64]{Preconditioner: pre, RelativeTolerance: 1e-10})
					if err != nil || !stats.Converged || stats.PreconditionerApplications == 0 {
						t.Fatal(stats, err)
					}
					actual := read(t, x)
					for i, v := range actual {
						if math.Abs(v-want[i]) > 1e-9 || math.IsNaN(v) {
							t.Fatal(actual, want)
						}
					}
					for i, v := range read(t, b) {
						if v != original[i] {
							t.Fatal("RHS mutated")
						}
					}
				}
				if err := w.Close(); err != nil {
					t.Fatal(err)
				}
				if _, err := w.Solve(ctx, op, view.Vector[float64]{}, view.Vector[float64]{}, Options[float64]{}); !errors.Is(err, ErrClosed) {
					t.Fatal(err)
				}
			})
			t.Run("DenseComplex", func(t *testing.T) {
				packed := []complex128{4, 1 + 1i, 1 - 1i, 5}
				v := resident(t, e, packed)
				var a view.Matrix[complex128]
				var err error
				if gpu {
					a, err = view.NewBufferMatrix[complex128](v.Buffer(), 2, 2)
				} else {
					a, err = view.NewMatrix(e.Device(), packed, 2, 2)
				}
				if err != nil {
					t.Fatal(err)
				}
				op, err := Dense(a)
				if err != nil {
					t.Fatal(err)
				}
				diag := resident(t, e, []complex128{4, 5})
				pre, err := Jacobi(diag)
				if err != nil {
					t.Fatal(err)
				}
				want := []complex128{1 + 1i, 2 - 3i}
				b := resident(t, e, []complex128{0, 0})
				x := resident(t, e, []complex128{0, 0})
				if err := op.Apply(ctx, e, b, resident(t, e, want)); err != nil {
					t.Fatal(err)
				}
				stats, err := CG(ctx, e, op, x, b, Options[complex128]{Preconditioner: pre, RelativeTolerance: 1e-10})
				if err != nil || !stats.Converged {
					t.Fatal(stats, err)
				}
				for i, v := range read(t, x) {
					if cmplx.Abs(v-want[i]) > 1e-9 || math.IsNaN(cmplx.Abs(v)) {
						t.Fatal(read(t, x), want)
					}
				}
			})
			t.Run("IterationLimit", func(t *testing.T) {
				a := resident(t, e, []float64{2, 1, 1, 2})
				var m view.Matrix[float64]
				var err error
				if gpu {
					m, err = view.NewBufferMatrix[float64](a.Buffer(), 2, 2)
				} else {
					data, _ := a.HostStorage()
					m, err = view.NewMatrix(e.Device(), data, 2, 2)
				}
				if err != nil {
					t.Fatal(err)
				}
				op, err := Dense(m)
				if err != nil {
					t.Fatal(err)
				}
				b := resident(t, e, []float64{1, 0})
				x := resident(t, e, []float64{0, 0})
				stats, err := CG(ctx, e, op, x, b, Options[float64]{RelativeTolerance: 1e-14, MaxIterations: 1})
				if !errors.Is(err, iterative.ErrNoConvergence) || stats.Converged || stats.Reason != iterative.StopIterationLimit {
					t.Fatal(stats, err)
				}
			})
		})
	}
}

// Compare identical resident sparse CG workloads, excluding setup, uploads,
// workspace construction and result download. Each timed solve resets x.
func BenchmarkResidentCG(b *testing.B) {
	ctx := context.Background()
	const side = 40
	const n = side * side
	offsets := make([]int32, n+1)
	var cols []int32
	var values []float64
	add := func(j int, v float64) { cols = append(cols, int32(j)); values = append(values, v) }
	for i := 0; i < n; i++ {
		if i >= side {
			add(i-side, -1)
		}
		if i%side > 0 {
			add(i-1, -1)
		}
		add(i, 4)
		if i%side < side-1 {
			add(i+1, -1)
		}
		if i < n-side {
			add(i+side, -1)
		}
		offsets[i+1] = int32(len(cols))
	}
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		b.Run(name, func(b *testing.B) {
			e := execution(b, gpu)
			var matrix sparse.CSRMatrix[float64]
			if gpu {
				a, err := sparse.NewDeviceCSR(ctx, e, n, n, offsets, cols, values)
				if err != nil {
					b.Fatal(err)
				}
				defer a.Close()
				matrix = a
			} else {
				a, err := view.NewCSR(e.Device(), n, n, offsets, cols, values)
				if err != nil {
					b.Fatal(err)
				}
				host, err := sparse.Host(a)
				if err != nil {
					b.Fatal(err)
				}
				matrix = host
			}
			a, err := CSR(matrix)
			if err != nil {
				b.Fatal(err)
			}
			rhs := make([]float64, n)
			for i := range rhs {
				rhs[i] = 1
			}
			r := resident(b, e, rhs)
			x := resident(b, e, make([]float64, n))
			w, err := NewCGWorkspace[float64](ctx, e, n)
			if err != nil {
				b.Fatal(err)
			}
			defer w.Close()
			opt := Options[float64]{RelativeTolerance: 1e-8}
			stats, err := w.Solve(ctx, a, x, r, opt)
			if err != nil || !stats.Converged {
				b.Fatal(stats, err)
			}
			iters, matvecs := stats.Iterations, stats.MatrixProducts
			ops := vectorOps[float64]()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := ops.Fill(ctx, e, x, 0); err != nil {
					b.Fatal(err)
				}
				if _, err := w.Solve(ctx, a, x, r, opt); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(iters), "iters/op")
			b.ReportMetric(float64(matvecs), "matvecs/op")
		})
	}
}
