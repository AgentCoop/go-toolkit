package learning_test

import (
	"context"
	"errors"
	"math"
	"os"
	"slices"
	"testing"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/clustering"
	"go-toolkit/algo/learning/decomposition"
	"go-toolkit/algo/learning/linear"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/backend/cuda"
	"go-toolkit/compute/device"
	"go-toolkit/ds/matrix/dense"
)

func openExec(t testing.TB, gpu bool) *compute.Execution {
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
	devs, err := rt.Devices(ctx)
	if gpu && (errors.Is(err, backend.ErrUnavailable) || err == nil && len(devs) == 0) {
		if os.Getenv("CUDA_REQUIRE_GPU") == "1" {
			t.Fatal("CUDA required", err)
		}
		t.Skipf("CUDA unavailable: %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range devs {
		if gpu && !d.HasFeature(device.Feature("cuda.numerical_ptx8.8")) {
			continue
		}
		dev, err := rt.Open(ctx, d.ID)
		if err != nil {
			t.Fatal(err)
		}
		e, err := rt.Execution(dev)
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
func matrix(t testing.TB, r, c int, x []float64) dense.Matrix[float64] {
	t.Helper()
	m, err := dense.New(r, c, x)
	if err != nil {
		t.Fatal(err)
	}
	return m
}
func near(t testing.TB, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatal(got, want)
	}
	for i, v := range got {
		if math.IsNaN(v) || math.IsInf(v, 0) || math.Abs(v-want[i]) > tol*max(1, math.Abs(want[i])) {
			t.Fatalf("[%d] got %.15g want %.15g", i, v, want[i])
		}
	}
}
func check(t testing.TB, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
func TestPhase1Backends(t *testing.T) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := openExec(t, gpu)
			t.Run("Regression", func(t *testing.T) { checkRegression(t, e) })
			t.Run("Logistic", func(t *testing.T) { checkLogistic(t, e) })
			t.Run("PCA", func(t *testing.T) { checkPCA(t, e) })
			t.Run("KMeans", func(t *testing.T) { checkKMeans(t, e) })
			t.Run("Validation", func(t *testing.T) { checkValidation(t, e) })
			x := matrix(t, 3, 1, []float64{-1, 0, 1})
			m, err := linear.FitRegression(context.Background(), e, x, []float64{1, 3, 5}, linear.RegressionOptions{})
			check(t, err)
			check(t, e.Device().Close())
			y, err := m.Predict(x)
			check(t, err)
			near(t, y, []float64{1, 3, 5}, 1e-10)
		})
	}
}
func checkRegression(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	x := matrix(t, 6, 2, []float64{0, 0, 1, 0, 0, 1, 2, 1, -1, 2, 3, -2})
	before := slices.Clone(x.Data())
	y := make([]float64, x.Rows())
	for i := range y {
		y[i] = 3 + 2*x.At(i, 0) - x.At(i, 1)
	}
	m, err := linear.FitRegression(ctx, e, x, y, linear.RegressionOptions{})
	check(t, err)
	near(t, m.Coefficients(), []float64{2, -1}, 1e-10)
	near(t, []float64{m.Intercept()}, []float64{3}, 1e-10)
	if m.Rank() != 2 {
		t.Fatal("rank", m.Rank())
	}
	p, err := m.Predict(x)
	check(t, err)
	near(t, p, y, 1e-10)
	m.Coefficients()[0] = 99
	near(t, m.Coefficients(), []float64{2, -1}, 1e-10)
	near(t, x.Data(), before, 0)
	// Collinear features: minimum-norm slopes (1,2).
	c := matrix(t, 4, 2, []float64{0, 0, 1, 2, 2, 4, 3, 6})
	m, err = linear.FitRegression(ctx, e, c, []float64{1, 6, 11, 16}, linear.RegressionOptions{})
	check(t, err)
	near(t, m.Coefficients(), []float64{1, 2}, 1e-10)
	if m.Rank() != 1 {
		t.Fatal(m.Rank())
	}
	near(t, []float64{m.Intercept()}, []float64{1}, 1e-10)
	// Ridge shrinks slope but not the intercept.
	c = matrix(t, 3, 1, []float64{-1, 0, 1})
	m, err = linear.FitRegression(ctx, e, c, []float64{1, 3, 5}, linear.RegressionOptions{L2: 2})
	check(t, err)
	near(t, m.Coefficients(), []float64{1}, 1e-10)
	near(t, []float64{m.Intercept()}, []float64{3}, 1e-10)
	// Underdetermined minimum-norm solution.
	wide := matrix(t, 2, 3, []float64{1, 0, 0, 0, 2, 0})
	m, err = linear.FitRegression(ctx, e, wide, []float64{3, 4}, linear.RegressionOptions{NoIntercept: true})
	check(t, err)
	near(t, m.Coefficients(), []float64{3, 2, 0}, 1e-10)
	// Constant design with intercept: all centered columns have zero rank.
	m, err = linear.FitRegression(ctx, e, matrix(t, 3, 1, []float64{.1, .1, .1}), []float64{1, 2, 3}, linear.RegressionOptions{})
	check(t, err)
	if m.Rank() != 0 {
		t.Fatal(m.Rank())
	}
	near(t, m.Coefficients(), []float64{0}, 1e-10)
	near(t, []float64{m.Intercept()}, []float64{2}, 1e-10)
}
func checkLogistic(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	x := matrix(t, 6, 1, []float64{-3, -2, -1, 1, 2, 3})
	y := []int{0, 0, 0, 1, 1, 1}
	o := linear.LogisticOptions{L2: .2, Tolerance: 1e-8, MaxIterations: 500}
	m, err := linear.FitLogistic(ctx, e, x, y, o)
	check(t, err)
	// Independent scalar root of the regularized score equation.
	lo, hi := 0.0, 10.0
	for i := 0; i < 80; i++ {
		w := (lo + hi) / 2
		g := .2 * w
		for _, a := range []float64{1, 2, 3} {
			g -= a / (3 * (1 + math.Exp(a*w)))
		}
		if g > 0 {
			hi = w
		} else {
			lo = w
		}
	}
	near(t, m.Coefficients(), []float64{(lo + hi) / 2}, 1e-6)
	near(t, []float64{m.Intercept()}, []float64{0}, 1e-8)
	if !m.Stats().Converged || m.Stats().GradientNorm > o.Tolerance {
		t.Fatal(m.Stats())
	}
	p, err := m.Predict(x)
	check(t, err)
	if !slices.Equal(p, y) {
		t.Fatal(p)
	}
	prob, err := m.PredictProba(matrix(t, 2, 1, []float64{-1000, 1000}))
	check(t, err)
	near(t, prob, []float64{0, 1}, 1e-10)
	m, err = linear.FitLogistic(ctx, e, x, y, linear.LogisticOptions{L2: .2, MaxIterations: 1, Tolerance: 1e-14})
	if !errors.Is(err, learning.ErrNoConvergence) || m == nil || m.Stats().Converged {
		t.Fatal(m, err)
	}
}
func checkPCA(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	x := matrix(t, 4, 2, []float64{1, 2, 2, 4, 3, 6, 4, 8})
	m, err := decomposition.FitPCA(ctx, e, x, decomposition.PCAOptions{Components: 1})
	check(t, err)
	near(t, m.Mean(), []float64{2.5, 5}, 1e-10)
	near(t, m.Components().Data(), []float64{1 / math.Sqrt(5), 2 / math.Sqrt(5)}, 1e-10)
	near(t, m.ExplainedVariance(), []float64{25.0 / 3}, 1e-10)
	near(t, m.ExplainedVarianceRatio(), []float64{1}, 1e-10)
	z, err := m.Transform(x)
	check(t, err)
	r, err := m.InverseTransform(z)
	check(t, err)
	near(t, r.Data(), x.Data(), 1e-10)
	wide := matrix(t, 2, 3, []float64{1, 2, 3, 3, 6, 9})
	m, err = decomposition.FitPCA(ctx, e, wide, decomposition.PCAOptions{Components: 1})
	check(t, err)
	z, err = m.Transform(wide)
	check(t, err)
	r, err = m.InverseTransform(z)
	check(t, err)
	near(t, r.Data(), wide.Data(), 1e-10)
	constant := matrix(t, 3, 2, []float64{.1, 2, .1, 2, .1, 2})
	m, err = decomposition.FitPCA(ctx, e, constant, decomposition.PCAOptions{})
	check(t, err)
	near(t, m.ExplainedVarianceRatio(), []float64{0, 0}, 0)
}
func checkKMeans(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	x := matrix(t, 6, 2, []float64{-1, 0, 0, 0, 1, 0, 9, 10, 10, 10, 11, 10})
	o := clustering.KMeansOptions{Clusters: 2, Seed: 7, Restarts: 3, BatchSize: 4}
	m, err := clustering.FitKMeans(ctx, e, x, o)
	check(t, err)
	centers := m.Centers()
	if centers.At(0, 0) > centers.At(1, 0) {
		near(t, centers.Data(), []float64{10, 10, 0, 0}, 1e-10)
	} else {
		near(t, centers.Data(), []float64{0, 0, 10, 10}, 1e-10)
	}
	near(t, []float64{m.Stats().Inertia}, []float64{4}, 1e-10)
	lbl, err := m.Predict(x)
	check(t, err)
	if !slices.Equal(lbl, m.Labels()) || lbl[0] == lbl[3] || !m.Stats().Converged {
		t.Fatal(lbl, m.Labels(), m.Stats())
	}
	again, err := clustering.FitKMeans(ctx, e, x, o)
	check(t, err)
	if !slices.Equal(again.Labels(), m.Labels()) {
		t.Fatal("seed not reproducible")
	}
	// Duplicate points allow empty clusters after tie-breaking but must converge.
	dup := matrix(t, 3, 1, []float64{9, 9, 9})
	m, err = clustering.FitKMeans(ctx, e, dup, clustering.KMeansOptions{Clusters: 3})
	check(t, err)
	near(t, m.Centers().Data(), []float64{9, 9, 9}, 0)
	if m.Stats().Inertia != 0 {
		t.Fatal(m.Stats())
	}
}
func checkValidation(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	x := matrix(t, 2, 1, []float64{1, 2})
	c, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := linear.FitRegression(c, e, x, []float64{1, 2}, linear.RegressionOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err := linear.FitRegression(ctx, nil, x, []float64{1, 2}, linear.RegressionOptions{}); !errors.Is(err, compute.ErrInvalidExecution) {
		t.Fatal(err)
	}
	if _, err := linear.FitLogistic(ctx, e, x, []int{0, 2}, linear.LogisticOptions{}); !errors.Is(err, learning.ErrInvalidLabel) {
		t.Fatal(err)
	}
	if _, err := decomposition.FitPCA(ctx, e, x, decomposition.PCAOptions{Components: 2}); !errors.Is(err, learning.ErrInvalidOption) {
		t.Fatal(err)
	}
	if _, err := clustering.FitKMeans(ctx, e, x, clustering.KMeansOptions{Clusters: 3}); !errors.Is(err, learning.ErrInvalidOption) {
		t.Fatal(err)
	}
	if _, err := linear.FitRegression(ctx, e, x, []float64{1, math.NaN()}, linear.RegressionOptions{}); !errors.Is(err, learning.ErrNonFinite) {
		t.Fatal(err)
	}
}
