package learning_test

import (
	"context"
	"fmt"
	"math/rand"
	"testing"

	"go-toolkit/algo/learning/bayes"
	"go-toolkit/algo/learning/clustering"
	"go-toolkit/algo/learning/decomposition"
	"go-toolkit/algo/learning/linear"
	"go-toolkit/ds/matrix/dense"
	"go-toolkit/ds/matrix/sparse/csr"
)

// Each row has 16 nonzero values; the dense and CSR learners see identical
// observations. A fresh model per iteration includes parameter allocation,
// partial-fit copy and (for Naive Bayes) derived distribution rebuilding.
func BenchmarkPhase9SparseFit(b *testing.B) {
	ctx := context.Background()
	const n = 256
	for _, p := range []int{1024, 16384} {
		x, err := dense.Zeros[float64](n, p)
		if err != nil {
			b.Fatal(err)
		}
		y := make([]int, n)
		rng := rand.New(rand.NewSource(42))
		for i := range y {
			y[i] = i % 2
			for j := 0; j < 16; {
				col := rng.Intn(p)
				if x.At(i, col) == 0 {
					x.Set(i, col, 1)
					j++
				}
			}
		}
		s, err := csr.FromDense(x)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(fmt.Sprintf("P%d", p), func(b *testing.B) {
			for _, sparse := range []bool{false, true} {
				name := "Dense"
				if sparse {
					name = "CSR"
				}
				b.Run("Logistic/"+name, func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						m, err := linear.NewOnlineLogistic(p, linear.OnlineOptions{LearningRate: .1, L2: .01})
						if err != nil {
							b.Fatal(err)
						}
						if sparse {
							err = m.PartialFitSparse(ctx, s, y)
						} else {
							err = m.PartialFit(ctx, x, y)
						}
						if err != nil {
							b.Fatal(err)
						}
					}
				})
				b.Run("MultinomialNB/"+name, func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						m, err := bayes.NewOnlineMultinomial(p, []int{0, 1}, bayes.CountOptions{})
						if err != nil {
							b.Fatal(err)
						}
						if sparse {
							err = m.PartialFitSparse(ctx, s, y)
						} else {
							err = m.PartialFit(ctx, x, y)
						}
						if err != nil {
							b.Fatal(err)
						}
					}
				})
				m, err := linear.NewOnlineLogistic(p, linear.OnlineOptions{})
				if err != nil {
					b.Fatal(err)
				}
				if err = m.PartialFitSparse(ctx, s, y); err != nil {
					b.Fatal(err)
				}
				b.Run("Predict/"+name, func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						var err error
						if sparse {
							_, err = m.PredictSparse(s)
						} else {
							_, err = m.Predict(x)
						}
						if err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		})
	}
}

// Timed model construction and 8 updates. Both paths use the same backend,
// seed/data and retained dimensions; incremental PCA includes its compact
// re-factorizations rather than storing all prior batch rows.
func BenchmarkPhase9Streaming(b *testing.B) {
	ctx := context.Background()
	const n = 1024
	const p = 8
	const batchSize = 128
	const components = 3
	x, err := dense.Zeros[float64](n, p)
	if err != nil {
		b.Fatal(err)
	}
	rng := rand.New(rand.NewSource(42))
	for i := 0; i < n; i++ {
		for j := 0; j < p; j++ {
			x.Set(i, j, float64(i%3)*3+rng.NormFloat64())
		}
	}
	batches := make([]dense.Matrix[float64], 0, n/batchSize)
	for i := 0; i < n; i += batchSize {
		batches = append(batches, matrix(b, batchSize, p, x.Data()[i*p:(i+batchSize)*p]))
	}
	b.Run("MiniBatchKMeans", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			m, err := clustering.NewMiniBatchKMeans(p, clustering.MiniBatchOptions{Clusters: 3, Seed: 42})
			if err != nil {
				b.Fatal(err)
			}
			for _, q := range batches {
				if err := m.PartialFit(ctx, q); err != nil {
					b.Fatal(err)
				}
			}
		}
	})
	b.Run("IncrementalPCA", func(b *testing.B) {
		e := openExec(b, false)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			m, err := decomposition.NewIncrementalPCA(p, decomposition.IncrementalPCAOptions{Components: components})
			if err != nil {
				b.Fatal(err)
			}
			for _, q := range batches {
				if err := m.PartialFit(ctx, e, q); err != nil {
					b.Fatal(err)
				}
			}
		}
	})
	b.Run("BatchPCA", func(b *testing.B) {
		e := openExec(b, false)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, err := decomposition.FitPCA(ctx, e, x, decomposition.PCAOptions{Components: components}); err != nil {
				b.Fatal(err)
			}
		}
	})
}
