package learning_test

import (
	"context"
	"fmt"
	"go-toolkit/algo/learning/ensemble"
	"go-toolkit/algo/learning/metric"
	"go-toolkit/algo/learning/tree"
	"math"
	"math/rand"
	"testing"
)

func BenchmarkPhase7GradientBoosting(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{1024, 8192} {
		const p = 8
		rng := rand.New(rand.NewSource(42))
		v := make([]float64, n*p)
		y := make([]float64, n)
		for i := 0; i < n; i++ {
			for j := 0; j < p; j++ {
				v[i*p+j] = rng.NormFloat64()
			}
			y[i] = 4*math.Sin(v[i*p]) + 2*v[i*p+1] - v[i*p+2]*v[i*p+2]
		}
		x := matrix(b, n, p, v)
		b.Run(fmt.Sprintf("N%d/Exact", n), func(b *testing.B) {
			b.ReportAllocs()
			var model *ensemble.GradientBoostingRegressor
			for i := 0; i < b.N; i++ {
				var err error
				model, err = ensemble.FitGradientBoostingRegressor(ctx, x, y, ensemble.BoostingOptions{Stages: 16, LearningRate: .15, Tree: tree.Options{MaxDepth: 3}})
				if err != nil {
					b.Fatal(err)
				}
			}
			b.StopTimer()
			pred, err := model.Predict(x)
			if err != nil {
				b.Fatal(err)
			}
			mse, err := metric.MSE(y, pred)
			if err != nil {
				b.Fatal(err)
			}
			b.ReportMetric(mse, "train_MSE")
		})
		b.Run(fmt.Sprintf("N%d/Histogram", n), func(b *testing.B) {
			b.ReportAllocs()
			var model *ensemble.GradientBoostingRegressor
			for i := 0; i < b.N; i++ {
				var err error
				model, err = ensemble.FitHistogramGradientBoostingRegressor(ctx, x, y, ensemble.HistogramBoostingOptions{Stages: 16, MaxBins: 64, LearningRate: .15, Tree: tree.HistogramOptions{MaxDepth: 3}})
				if err != nil {
					b.Fatal(err)
				}
			}
			b.StopTimer()
			pred, err := model.Predict(x)
			if err != nil {
				b.Fatal(err)
			}
			mse, err := metric.MSE(y, pred)
			if err != nil {
				b.Fatal(err)
			}
			b.ReportMetric(mse, "train_MSE")
		})
	}
}
