package learning_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/bayes"
	"go-toolkit/algo/learning/gaussianprocess"
	"go-toolkit/algo/learning/sequence"
	"go-toolkit/ds/matrix/dense"
)

// GP fit includes covariance construction and native Cholesky; classification
// includes up to 25 Newton iterations. Input data is constructed outside timing.
func BenchmarkPhase10GP(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{64, 256} {
		v, y, labels := make([]float64, 2*n), make([]float64, n), make([]int, n)
		for i := range y {
			a := 6*float64(i)/float64(n) - 3
			v[2*i], v[2*i+1] = a, math.Sin(a)
			y[i] = math.Sin(a)
			if a > 0 {
				labels[i] = 1
			}
		}
		x := matrix(b, n, 2, v)
		b.Run(fmt.Sprintf("N%d", n), func(b *testing.B) {
			b.Run("Regression", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_, err := gaussianprocess.FitRegression(ctx, x, y, gaussianprocess.RegressionOptions{NoiseVariance: .05})
					if err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("Classification", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					m, err := gaussianprocess.FitClassification(ctx, x, labels, gaussianprocess.ClassificationOptions{MaxIterations: 25})
					if m == nil || err != nil && !errors.Is(err, learning.ErrNoConvergence) {
						b.Fatal(err)
					}
				}
			})
		})
	}
}

// Fits known-noise and variational Bayesian regressors on identical data.
// Variational updates are capped at 20 coordinate iterations.
func BenchmarkPhase10Bayes(b *testing.B) {
	ctx := context.Background()
	const p = 8
	for _, n := range []int{256, 1024} {
		rng := rand.New(rand.NewSource(42))
		v, y := make([]float64, n*p), make([]float64, n)
		for i := range y {
			for j := 0; j < p; j++ {
				a := rng.NormFloat64()
				v[i*p+j] = a
				y[i] += a * float64(j+1) / p
			}
			y[i] += .2 * rng.NormFloat64()
		}
		x := matrix(b, n, p, v)
		b.Run(fmt.Sprintf("N%d", n), func(b *testing.B) {
			b.Run("Bayesian", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_, err := bayes.FitBayesianRegression(ctx, x, y, bayes.BayesianLinearOptions{NoiseVariance: .04})
					if err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("Variational", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					m, err := bayes.FitVariationalRegression(ctx, x, y, bayes.VariationalOptions{MaxIterations: 20})
					if m == nil || err != nil && !errors.Is(err, learning.ErrNoConvergence) {
						b.Fatal(err)
					}
				}
			})
		})
	}
}

// HMM: four states, four symbols. CRF: four labels, four features in four
// independent sequences; ten optimizer steps. Kalman: 2D state, 1D observation.
func BenchmarkPhase10Sequence(b *testing.B) {
	ctx := context.Background()
	init := []float64{.25, .25, .25, .25}
	tr, e := make([]float64, 16), make([]float64, 16)
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			tr[i*4+j], e[i*4+j] = .1, .1
			if i == j {
				tr[i*4+j], e[i*4+j] = .7, .7
			}
		}
	}
	hmm, err := sequence.NewHMM(init, matrix(b, 4, 4, tr), matrix(b, 4, 4, e))
	if err != nil {
		b.Fatal(err)
	}
	ss, err := sequence.NewStateSpace(sequence.StateSpaceOptions{
		Transition: matrix(b, 2, 2, []float64{1, 1, 0, 1}), Observation: matrix(b, 1, 2, []float64{1, 0}),
		ProcessCovariance: matrix(b, 2, 2, []float64{.01, .02, .02, .04}), ObservationCovariance: matrix(b, 1, 1, []float64{.2}),
		InitialMean: []float64{0, 0}, InitialCovariance: matrix(b, 2, 2, []float64{1, 0, 0, 1}),
	})
	if err != nil {
		b.Fatal(err)
	}
	for _, n := range []int{128, 512} {
		rng := rand.New(rand.NewSource(42))
		obs := make([]int, n)
		v := make([]float64, n)
		q := make([]dense.Matrix[float64], 4)
		labels := make([][]int, 4)
		for i := range obs {
			obs[i] = (i / 8) % 4
			if rng.Float64() < .15 {
				obs[i] = rng.Intn(4)
			}
			v[i] = float64(i) + .1*rng.NormFloat64()
		}
		for i := range q {
			data := make([]float64, n)
			labels[i] = make([]int, n/4)
			for j := range labels[i] {
				c := obs[i*n/4+j]
				labels[i][j] = c
				data[4*j+c] = 1
			}
			q[i] = matrix(b, n/4, 4, data)
		}
		x := matrix(b, n, 1, v)
		b.Run(fmt.Sprintf("T%d", n), func(b *testing.B) {
			b.Run("ForwardBackward", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_, err := hmm.ForwardBackward(ctx, obs)
					if err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("Viterbi", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_, _, err := hmm.Viterbi(ctx, obs)
					if err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("BaumWelch", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					m, err := sequence.FitBaumWelch(ctx, hmm, [][]int{obs}, sequence.BaumWelchOptions{MaxIterations: 5})
					if m == nil || err != nil && !errors.Is(err, learning.ErrNoConvergence) {
						b.Fatal(err)
					}
				}
			})
			b.Run("CRF", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					m, err := sequence.FitCRF(ctx, q, labels, sequence.CRFOptions{MaxIterations: 10})
					if m == nil || err != nil && !errors.Is(err, learning.ErrNoConvergence) {
						b.Fatal(err)
					}
				}
			})
			b.Run("KalmanSmooth", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_, err := ss.Smooth(ctx, x)
					if err != nil {
						b.Fatal(err)
					}
				}
			})
		})
	}
}
