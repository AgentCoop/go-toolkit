package learning_test

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"testing"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/anomaly"
	"go-toolkit/algo/learning/clustering"
	"go-toolkit/algo/learning/decomposition"
	"go-toolkit/algo/learning/density"
)

func BenchmarkPhase8Fit(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{256, 1024} {
		rng := rand.New(rand.NewSource(42))
		v := make([]float64, n*4)
		for i := 0; i < n; i++ {
			for j := 0; j < 4; j++ {
				v[i*4+j] = 2 + float64(i%3)*3 + rng.Float64()
			}
		}
		x := matrix(b, n, 4, v)
		b.Run(fmt.Sprintf("N%d", n), func(b *testing.B) {
			b.Run("DBSCAN", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_, err := clustering.FitDBSCAN(ctx, x, clustering.DBSCANOptions{Epsilon: .6, MinSamples: 4})
					if err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("Ward", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_, err := clustering.FitAgglomerative(ctx, x, clustering.AgglomerativeOptions{Clusters: 3, Linkage: clustering.Ward})
					if err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("FullGMM", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					m, err := density.FitFullGaussianMixture(ctx, x, density.FullMixtureOptions{Components: 3, MaxIterations: 30, Seed: 42})
					if m == nil || err != nil && !errors.Is(err, learning.ErrNoConvergence) {
						b.Fatal(err)
					}
				}
			})
			b.Run("NMF", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					m, err := decomposition.FitNMF(ctx, x, decomposition.NMFOptions{Components: 2, MaxIterations: 30, Seed: 42})
					if m == nil || err != nil && !errors.Is(err, learning.ErrNoConvergence) {
						b.Fatal(err)
					}
				}
			})
			b.Run("IsolationForest", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_, err := anomaly.FitIsolationForest(ctx, x, anomaly.IsolationOptions{Trees: 50, SampleSize: min(n, 128), Seed: 42, Contamination: .1})
					if err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("LOF", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_, err := anomaly.FitLOF(ctx, x, anomaly.LOFOptions{K: 10})
					if err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("RobustCovariance", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					m, err := anomaly.FitRobustCovariance(ctx, x, anomaly.RobustCovarianceOptions{MaxIterations: 30})
					if m == nil || err != nil && !errors.Is(err, learning.ErrNoConvergence) {
						b.Fatal(err)
					}
				}
			})
		})
	}
}

// Includes PCA workspace creation, backend transfer, whitening and fixed-point extraction.
func BenchmarkPhase8ICA(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{256, 1024} {
		b.Run(fmt.Sprintf("N%d", n), func(b *testing.B) {
			e := openExec(b, false)
			rng := rand.New(rand.NewSource(42))
			v := make([]float64, n*4)
			for i := 0; i < n; i++ {
				a, c := rng.Float64(), rng.Float64()
				v[4*i], v[4*i+1], v[4*i+2], v[4*i+3] = a+c, a-2*c, 3*a+c, a+4*c
			}
			x := matrix(b, n, 4, v)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				m, err := decomposition.FitICA(ctx, e, x, decomposition.ICAOptions{Components: 2, MaxIterations: 100, Seed: 42})
				if m == nil || err != nil && !errors.Is(err, learning.ErrNoConvergence) {
					b.Fatal(err)
				}
			}
		})
	}
}
