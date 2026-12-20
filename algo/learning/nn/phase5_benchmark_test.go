package nn_test

import (
	"context"
	"fmt"
	"math"
	"testing"

	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/learning/loss"
	"go-toolkit/algo/learning/nn/activation"
	"go-toolkit/algo/learning/nn/layer/convolution"
	"go-toolkit/algo/learning/nn/layer/linear"
	"go-toolkit/algo/learning/nn/layer/pooling"
	"go-toolkit/algo/learning/nn/model"
	"go-toolkit/algo/learning/nn/training"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
)

func BenchmarkPhase5RowAD(b *testing.B) {
	for _, s := range [][2]int{{128, 256}, {512, 1024}} {
		for _, gpu := range []bool{false, true} {
			name := "CPU"
			if gpu {
				name = "CUDA"
			}
			b.Run(fmt.Sprintf("N%dC%d/%s", s[0], s[1], name), func(b *testing.B) {
				e := execution(b, gpu)
				b.Run("Float64", func(b *testing.B) { benchRow(b, e, must(ad.New(context.Background(), e)), s[0], s[1]) })
				b.Run("Float32", func(b *testing.B) { benchRow(b, e, must(ad.NewFloat32(context.Background(), e)), s[0], s[1]) })
			})
		}
	}
}
func benchRow[T ad.Real](b *testing.B, e *compute.Execution, t *ad.TapeOf[T], rows, cols int) {
	ctx := context.Background()
	defer func() { check(b, t.Close()) }()
	w := must(resident.New(ctx, e))
	defer func() { check(b, w.Close()) }()
	data := make([]T, rows*cols)
	for i := range data {
		data[i] = T(math.Sin(float64(i) * .07))
	}
	x := must(resident.Upload(ctx, w, data))
	run := func() {
		check(b, t.Reset(ctx))
		a := must(t.Borrow(ctx, rows, cols, x, true))
		z := must(t.NormalizeRows(ctx, a, 1e-5, false))
		z = must(t.LogSoftmaxRows(ctx, z))
		z = must(t.Mean(ctx, z))
		check(b, t.Backward(ctx, z))
	}
	run()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
}

// BenchmarkPhase5CNN measures all work of one FP64 Adam update with resident
// inputs, cached patch maps and reused tape buffers: conv, ReLU, max pool,
// dense, MSE; no initialization or host dataset transfer in the timed loop.
func BenchmarkPhase5CNN(b *testing.B) {
	ctx := context.Background()
	for _, batch := range []int{8, 64} {
		for _, gpu := range []bool{false, true} {
			name := "CPU"
			if gpu {
				name = "CUDA"
			}
			b.Run(fmt.Sprintf("N%d/%s", batch, name), func(b *testing.B) {
				e := execution(b, gpu)
				c := convolution.New2D(convolution.Image{Height: 8, Width: 8, Channels: 1}, convolution.Options{Window: convolution.Window{Height: 3, Width: 3}, OutChannels: 8})
				p := pooling.New2D(pooling.Image{Height: 6, Width: 6, Channels: 8}, pooling.Window{Height: 2, Width: 2, StrideHeight: 2, StrideWidth: 2}, pooling.Max)
				m := must(model.NewSequential(ctx, e, 64, 7, c, activation.New(activation.ReLU), p, linear.New(4, linear.Options{})))
				b.Cleanup(func() { check(b, m.Close()) })
				x, y := make([]float64, batch*64), make([]float64, batch*4)
				for i := range x {
					x[i] = math.Sin(float64(i) * .1)
				}
				for i := range y {
					y[i] = math.Cos(float64(i) * .2)
				}
				d := must(training.NewDataset(ctx, e, mat(batch, 64, x), mat(batch, 4, y), loss.SquaredError))
				b.Cleanup(func() { check(b, d.Close()) })
				tr := must(training.New(ctx, m, stochastic.Config{Kind: stochastic.Adam, LearningRate: .001}))
				b.Cleanup(func() { check(b, tr.Close()) })
				_, err := tr.Step(ctx, d)
				check(b, err)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					_, err := tr.Step(ctx, d)
					check(b, err)
				}
			})
		}
	}
}
