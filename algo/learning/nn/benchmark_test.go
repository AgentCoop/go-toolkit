package nn_test

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"go-toolkit/algo/learning/loss"
	"go-toolkit/algo/learning/nn/activation"
	"go-toolkit/algo/learning/nn/model"
	"go-toolkit/algo/learning/nn/training"
	"go-toolkit/algo/optimization/stochastic"
)

// BenchmarkPhase4TrainStep measures a complete MLP Adam update, including
// tape reset/reuse (Phase 5 onward), forward, backward, finite checks, gradient
// packing and optimizer commit. Data and parameters are already resident.
func BenchmarkPhase4TrainStep(b *testing.B) {
	ctx := context.Background()
	for _, s := range [][4]int{{32, 16, 32, 4}, {128, 32, 64, 8}, {512, 64, 128, 16}} {
		n, p, h, q := s[0], s[1], s[2], s[3]
		rng := rand.New(rand.NewSource(42))
		data := make([]float64, n*p)
		targets := make([]float64, n*q)
		for i := range data {
			data[i] = rng.NormFloat64() * .5
		}
		for i := 0; i < n; i++ {
			for j := 0; j < q; j++ {
				var z float64
				for k := 0; k < p; k++ {
					z += data[i*p+k] * math.Sin(float64(j+k+1)) / float64(p)
				}
				targets[i*q+j] = math.Tanh(z)
			}
		}
		x, y := mat(n, p, data), mat(n, q, targets)
		b.Run(fmt.Sprintf("N%dP%dH%dO%d", n, p, h, q), func(b *testing.B) {
			for _, gpu := range []bool{false, true} {
				name := "ComputeCPU"
				if gpu {
					name = "CUDA"
				}
				b.Run(name, func(b *testing.B) {
					e := execution(b, gpu)
					m := must(model.NewMLP(ctx, e, model.MLPOptions{Widths: []int{p, h, q}, Hidden: activation.Tanh, Seed: 7}))
					b.Cleanup(func() { check(b, m.Close()) })
					d := must(training.NewDataset(ctx, e, x, y, loss.SquaredError))
					b.Cleanup(func() { check(b, d.Close()) })
					tr := must(training.New(ctx, m, stochastic.Config{Kind: stochastic.Adam, LearningRate: .001}))
					b.Cleanup(func() { check(b, tr.Close()) })
					initial := must(tr.Evaluate(ctx, d, 0))
					near(b, []float64{initial}, []float64{must(loss.SquaredError.Evaluate(y, must(m.Predict(ctx, x))))}, 1e-10)
					near(b, []float64{must(tr.Step(ctx, d))}, []float64{initial}, 1e-10)
					if after := must(tr.Evaluate(ctx, d, 0)); after >= initial {
						b.Fatalf("loss did not decrease: %g >= %g", after, initial)
					}
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						_, err := tr.Step(ctx, d)
						check(b, err)
					}
				})
			}
		})
	}
}
