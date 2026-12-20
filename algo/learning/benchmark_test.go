package learning_test

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"go-toolkit/algo/learning/clustering"
	"go-toolkit/algo/learning/decomposition"
	"go-toolkit/algo/learning/linear"
	"go-toolkit/compute"
)

// BenchmarkPhase1Fit compares end-to-end fitting only (including workspace
// allocation and any host/device copies) on the same deterministic datasets.
// Device/runtime setup, input generation and prediction checks are untimed.
func BenchmarkPhase1Fit(b *testing.B) {
	ctx := context.Background()
	for _, sz := range [][2]int{{128, 4}, {1024, 8}} {
		n, p := sz[0], sz[1]
		rng := rand.New(rand.NewSource(42))
		xdata := make([]float64, n*p)
		coef := make([]float64, p)
		for j := range coef {
			coef[j] = float64(j+1) / float64(p)
		}
		y := make([]float64, n)
		labels := make([]int, n)
		groups := make([]float64, n*p)
		for i := 0; i < n; i++ {
			y[i] = 2
			var logit float64
			for j := 0; j < p; j++ {
				v := 2*rng.Float64() - 1
				xdata[i*p+j] = v
				y[i] += v * coef[j]
				logit += v * coef[j]
				groups[i*p+j] = float64(i%4)*5 + (rng.Float64()-.5)*.2
			}
			if rng.Float64() < 1/(1+math.Exp(-logit)) {
				labels[i] = 1
			}
		}
		x := matrix(b, n, p, xdata)
		clusters := matrix(b, n, p, groups)
		type workload struct {
			name string
			run  func(testing.TB, *compute.Execution, bool) error
		}
		workloads := []workload{
			{"Regression", func(tb testing.TB, e *compute.Execution, verify bool) error {
				m, err := linear.FitRegression(ctx, e, x, y, linear.RegressionOptions{})
				if err != nil {
					return err
				}
				if verify {
					near(tb, m.Coefficients(), coef, 1e-8)
					near(tb, []float64{m.Intercept()}, []float64{2}, 1e-8)
				}
				return nil
			}},
			{"Logistic", func(tb testing.TB, e *compute.Execution, verify bool) error {
				m, err := linear.FitLogistic(ctx, e, x, labels, linear.LogisticOptions{L2: .2, Tolerance: 1e-5, MaxIterations: 1000})
				if err != nil {
					return err
				}
				if verify && !m.Stats().Converged {
					return fmt.Errorf("logistic did not converge")
				}
				return nil
			}},
			{"KMeans", func(tb testing.TB, e *compute.Execution, verify bool) error {
				m, err := clustering.FitKMeans(ctx, e, clusters, clustering.KMeansOptions{Clusters: 4, Seed: 7, BatchSize: 256})
				if err != nil {
					return err
				}
				if verify && m.Stats().Inertia >= float64(n*p)*.02 {
					return fmt.Errorf("unexpected cluster inertia: %v", m.Stats().Inertia)
				}
				return nil
			}},
			{"PCA", func(tb testing.TB, e *compute.Execution, verify bool) error {
				m, err := decomposition.FitPCA(ctx, e, x, decomposition.PCAOptions{})
				if err != nil {
					return err
				}
				if verify {
					z, err := m.Transform(x)
					if err != nil {
						return err
					}
					r, err := m.InverseTransform(z)
					if err != nil {
						return err
					}
					near(tb, r.Data(), x.Data(), 1e-8)
				}
				return nil
			}},
		}
		for _, w := range workloads {
			b.Run(fmt.Sprintf("%s/N%dP%d", w.name, n, p), func(b *testing.B) {
				for _, gpu := range []bool{false, true} {
					name := "CPU"
					if gpu {
						name = "CUDA"
					}
					b.Run(name, func(b *testing.B) {
						e := openExec(b, gpu)
						check(b, w.run(b, e, true))
						b.ReportAllocs()
						b.ResetTimer()
						for i := 0; i < b.N; i++ {
							check(b, w.run(b, e, false))
						}
					})
				}
			})
		}
	}
}
