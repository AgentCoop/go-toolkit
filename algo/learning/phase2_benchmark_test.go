package learning_test

import (
	"context"
	"fmt"
	"math/rand"
	"testing"

	"go-toolkit/algo/learning/bayes"
	"go-toolkit/algo/learning/density"
	"go-toolkit/algo/learning/ensemble"
	"go-toolkit/algo/learning/neighbors"
	"go-toolkit/algo/learning/svm"
	"go-toolkit/algo/learning/tree"
)

// BenchmarkPhase2 measures native CPU reference fits and separate inference
// on a 32-row query batch. The dataset is deterministic and created untimed.
// The two forest configurations use exactly the same bootstrap seeds.
func BenchmarkPhase2(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{128, 1024} {
		const p = 8
		rng := rand.New(rand.NewSource(42))
		data := make([]float64, n*p)
		labels := make([]int, n)
		y := make([]float64, n)
		for i := 0; i < n; i++ {
			labels[i] = i % 2
			for j := 0; j < p; j++ {
				data[i*p+j] = float64(labels[i])*3 + rng.NormFloat64()*.35
				y[i] += data[i*p+j] / float64(p)
			}
		}
		x := matrix(b, n, p, data)
		q := matrix(b, 32, p, data[:32*p])
		b.Run(fmt.Sprintf("N%dP%d", n, p), func(b *testing.B) {
			benchModel(b, "KNN", func() (*neighbors.Classifier, error) {
				return neighbors.FitClassifier(ctx, x, labels, neighbors.Options{K: 5})
			}, func(m *neighbors.Classifier) ([]int, error) { return m.Predict(q) })
			benchModel(b, "GaussianNB", func() (*bayes.Classifier, error) {
				return bayes.FitGaussian(ctx, x, labels, bayes.GaussianOptions{})
			}, func(m *bayes.Classifier) ([]int, error) { return m.Predict(q) })
			benchModel(b, "CART", func() (*tree.Classifier, error) {
				return tree.FitClassifier(ctx, x, labels, tree.Options{})
			}, func(m *tree.Classifier) ([]int, error) { return m.Predict(q) })
			for _, workers := range []int{1, 0} {
				name := "Forest/OneWorker"
				if workers == 0 {
					name = "Forest/AutoWorkers"
				}
				benchModel(b, name, func() (*ensemble.ForestClassifier, error) {
					return ensemble.FitForestClassifier(ctx, x, labels, ensemble.ForestOptions{Trees: 32, Workers: workers, Seed: 7})
				}, func(m *ensemble.ForestClassifier) ([]int, error) { return m.Predict(q) })
			}
			benchModel(b, "BoostedCART", func() (*ensemble.GradientBoostingRegressor, error) {
				return ensemble.FitGradientBoostingRegressor(ctx, x, y, ensemble.BoostingOptions{Stages: 32, Seed: 7})
			}, func(m *ensemble.GradientBoostingRegressor) ([]float64, error) { return m.Predict(q) })
			benchModel(b, "SVM/RBF", func() (*svm.Classifier, error) {
				return svm.FitClassifier(ctx, x, labels, svm.Options{Kernel: svm.RBF, Tolerance: 1e-4})
			}, func(m *svm.Classifier) ([]int, error) { return m.Predict(q) })
			benchModel(b, "KDE", func() (*density.KDE, error) {
				return density.FitKDE(ctx, x, density.KDEOptions{Bandwidth: .5})
			}, func(m *density.KDE) ([]float64, error) { return m.ScoreSamples(q) })
			benchModel(b, "DiagonalGMM", func() (*density.GaussianMixture, error) {
				return density.FitGaussianMixture(ctx, x, density.MixtureOptions{Components: 2, Seed: 7})
			}, func(m *density.GaussianMixture) ([]int, error) { return m.Predict(q) })
		})
	}
}

func benchModel[M, R any](b *testing.B, name string, fit func() (M, error), predict func(M) (R, error)) {
	b.Run(name, func(b *testing.B) {
		m, err := fit()
		check(b, err)
		_, err = predict(m)
		check(b, err)
		b.Run("Fit", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				_, err := fit()
				check(b, err)
			}
		})
		b.Run("Predict32", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				_, err := predict(m)
				check(b, err)
			}
		})
	})
}
