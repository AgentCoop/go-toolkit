package autodiff_test

import (
	"context"
	"fmt"
	"math"
	"testing"

	"go-toolkit/algo/internal/resident"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/optimization/stochastic/adam"
)

// BenchmarkPhase3Adam times full validated optimizer steps with fixed
// gradients and preallocated parameters/history. Only resident status flags
// cross the device boundary during compute-backed steps.
func BenchmarkPhase3Adam(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{1024, 65536, 1048576} {
		initial, gradient := make([]float64, n), make([]float64, n)
		for i := range initial {
			initial[i] = math.Sin(float64(i))
			gradient[i] = .01 * math.Cos(float64(i))
		}
		b.Run(fmt.Sprintf("N%d", n), func(b *testing.B) {
			b.Run("Native", func(b *testing.B) {
				p := append([]float64(nil), initial...)
				o := must(adam.New(n, adam.Options{}))
				check(b, o.Step(ctx, p, gradient))
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					check(b, o.Step(ctx, p, gradient))
				}
			})
			for _, gpu := range []bool{false, true} {
				name := "ComputeCPU"
				if gpu {
					name = "CUDA"
				}
				b.Run(name, func(b *testing.B) {
					e := execution(b, gpu)
					w := must(resident.New(ctx, e))
					b.Cleanup(func() { check(b, w.Close()) })
					p := must(resident.Upload(ctx, w, initial))
					g := must(resident.Upload(ctx, w, gradient))
					o := must(adam.NewResident(ctx, e, n, adam.Options{}))
					b.Cleanup(func() { check(b, o.Close()) })
					check(b, o.Step(ctx, p, g))
					want := append([]float64(nil), initial...)
					native := must(adam.New(n, adam.Options{}))
					check(b, native.Step(ctx, want, gradient))
					near(b, must(resident.Download(ctx, w, p)), want, 1e-10)
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						check(b, o.Step(ctx, p, g))
					}
				})
			}
		})
	}
}

// BenchmarkPhase3Tape times creating a fresh tape, affine forward pass,
// squared loss, backward pass and tape close. Input matrices are resident,
// and gradient validation is included; no parameter update is timed.
func BenchmarkPhase3Tape(b *testing.B) {
	ctx := context.Background()
	for _, n := range []int{16, 64, 128} {
		b.Run(fmt.Sprintf("N%d", n), func(b *testing.B) {
			for _, gpu := range []bool{false, true} {
				name := "ComputeCPU"
				if gpu {
					name = "CUDA"
				}
				b.Run(name, func(b *testing.B) {
					e := execution(b, gpu)
					w := must(resident.New(ctx, e))
					b.Cleanup(func() { check(b, w.Close()) })
					data := make([]float64, n*n)
					for i := range data {
						data[i] = math.Sin(float64(i)) * .1
					}
					x := must(resident.Upload(ctx, w, data))
					weights := must(resident.Upload(ctx, w, data))
					bias := must(resident.Upload(ctx, w, make([]float64, n)))
					run := func(verify bool) {
						t := must(ad.New(ctx, e))
						defer func() { check(b, t.Close()) }()
						tx := must(t.Borrow(ctx, n, n, x, false))
						tw := must(t.Borrow(ctx, n, n, weights, true))
						tb := must(t.Borrow(ctx, 1, n, bias, true))
						pred := must(t.AddBias(ctx, must(t.MatMul(ctx, tx, tw)), tb))
						loss := must(t.Mean(ctx, must(t.Square(ctx, pred))))
						check(b, t.Backward(ctx, loss))
						if verify {
							var expected float64
							for i := 0; i < n; i++ {
								for j := 0; j < n; j++ {
									var d float64
									for k := 0; k < n; k++ {
										d += data[i*n+k] * data[k*n+j]
									}
									expected += d * d / float64(n*n)
								}
							}
							near(b, must(t.Values(ctx, loss)), []float64{expected}, 1e-9)
						}
					}
					run(true)
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						run(false)
					}
				})
			}
		})
	}
}
