package decomposition

import (
	"context"
	"errors"
	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/backend/cuda"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/linalg"
	"math"
	"math/cmplx"
	"os"
	"slices"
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
func closeFactor(t testing.TB, f interface{ Close() error }) {
	t.Helper()
	t.Cleanup(func() {
		if err := f.Close(); err != nil {
			t.Error(err)
		}
	})
}
func rhs(a, x []complex128, mode direct.Transpose) []complex128 {
	n := len(x)
	b := make([]complex128, n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			v := a[i*n+j]
			if mode == direct.NoTranspose {
				b[i] += v * x[j]
			} else {
				if mode == direct.ConjugateTransposed {
					v = cmplx.Conj(v)
				}
				b[j] += v * x[i]
			}
		}
	}
	return b
}
func near(t testing.TB, x, w []complex128) {
	t.Helper()
	if len(x) != len(w) {
		t.Fatal(x, w)
	}
	for i, v := range x {
		if math.IsNaN(cmplx.Abs(v)) || cmplx.Abs(v-w[i]) > 1e-10 {
			t.Fatal(x, w)
		}
	}
}
func TestBackends(t *testing.T) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := execution(t, gpu)
			ctx := context.Background()
			t.Run("LU", func(t *testing.T) {
				a := []complex128{0, 2 + 1i, 3 - 2i, 1 - 1i}
				copyA := slices.Clone(a)
				want := []complex128{1 + 2i, 3 - 1i}
				f, err := FactorLU(ctx, e, 2, a)
				if err != nil {
					t.Fatal(err)
				}
				closeFactor(t, f)
				if !slices.Equal(a, copyA) {
					t.Fatal("input modified")
				}
				var fac direct.Factor[complex128] = f
				for _, mode := range []direct.Transpose{direct.NoTranspose, direct.Transposed, direct.ConjugateTransposed} {
					b := rhs(a, want, mode)
					bc := slices.Clone(b)
					x, err := direct.Solve(ctx, fac, b, mode)
					if err != nil {
						t.Fatal(err)
					}
					near(t, x, want)
					if !slices.Equal(b, bc) {
						t.Fatal("rhs changed")
					}
				}
				// Independent resident RHS with two columns.
				b := rhs(a, want, direct.NoTranspose)
				resident, err := allocate(ctx, e, 4, []complex128{b[0], 2 * b[0], b[1], 2 * b[1]})
				if err != nil {
					t.Fatal(err)
				}
				defer resident.close()
				m, err := resident.matrix(2, 2)
				if err != nil {
					t.Fatal(err)
				}
				if err := f.SolveResident(ctx, m, direct.NoTranspose); err != nil {
					t.Fatal(err)
				}
				x, err := resident.read(ctx)
				if err != nil {
					t.Fatal(err)
				}
				near(t, x, []complex128{want[0], 2 * want[0], want[1], 2 * want[1]})
				condition, err := direct.EstimateDenseCondition(ctx, 2, a, fac, direct.ConditionOptions{})
				if err != nil || condition.Condition < 1 {
					t.Fatal(condition, err)
				}
				if err := f.Close(); err != nil {
					t.Fatal(err)
				}
				if _, err := f.Solve(ctx, b); !errors.Is(err, ErrClosed) {
					t.Fatal(err)
				}
			})
			t.Run("Cholesky", func(t *testing.T) {
				a := []complex128{5, 1 + 2i, 1 - 2i, 4}
				want := []complex128{1 + 3i, 2 - 2i}
				for _, tri := range []linalg.Triangle{linalg.Lower, linalg.Upper} {
					f, err := FactorCholesky(ctx, e, 2, a, tri)
					if err != nil {
						t.Fatal(err)
					}
					closeFactor(t, f)
					for _, mode := range []direct.Transpose{direct.NoTranspose, direct.Transposed, direct.ConjugateTransposed} {
						b := rhs(a, want, mode)
						x, err := direct.Solve(ctx, f, b, mode)
						if err != nil {
							t.Fatal(err)
						}
						near(t, x, want)
					}
				}
			})
			t.Run("QR", func(t *testing.T) {
				a := []complex128{1 + 1i, 2, 2, 1 - 2i, 1, 1 + 1i}
				f, err := FactorQR(ctx, e, 3, 2, a)
				if err != nil {
					t.Fatal(err)
				}
				closeFactor(t, f)
				for _, want := range [][]complex128{{2 + 1i, -1 + 1i}, {1 - 2i, 2 - 1i}} {
					b := make([]complex128, 3)
					for i := 0; i < 3; i++ {
						b[i] = a[2*i]*want[0] + a[2*i+1]*want[1]
					}
					x, err := f.LeastSquares(ctx, b)
					if err != nil {
						t.Fatal(err)
					}
					near(t, x, want)
				}
			})
			t.Run("Float32", func(t *testing.T) {
				f, err := FactorLU(ctx, e, 2, []float32{2, 1, 1, 2})
				if err != nil {
					t.Fatal(err)
				}
				closeFactor(t, f)
				x, err := f.Solve(ctx, []float32{4, 5})
				if err != nil || len(x) != 2 || math.Abs(float64(x[0]-1)) > 1e-5 || math.Abs(float64(x[1]-2)) > 1e-5 {
					t.Fatal(x, err)
				}
			})
		})
	}
}
