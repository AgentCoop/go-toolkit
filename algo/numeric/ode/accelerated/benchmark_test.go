package accelerated

import (
	"context"
	"fmt"
	"math"
	"testing"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/vector"
)

type rk45Workload struct {
	initial, expected []float64
	step              float64
	native            ode.RHSFunc
	resident          func(testing.TB, *compute.Execution, bool) (RHSFunc, AsyncRHSFunc)
}

// The original dispatch-overhead workload remains independently runnable.
func BenchmarkRK45Backends(b *testing.B) {
	benchmarkRK45(b, func(n int) rk45Workload {
		initial, expected := make([]float64, n), make([]float64, n)
		for i := range initial {
			initial[i], expected[i] = 1, math.E
		}
		return rk45Workload{initial: initial, expected: expected, step: .125,
			native: func(_ context.Context, _ float64, y, d []float64) error { copy(d, y); return nil },
			resident: func(_ testing.TB, _ *compute.Execution, _ bool) (RHSFunc, AsyncRHSFunc) {
				ops := vector.Float64()
				return func(c context.Context, e *compute.Execution, _ float64, y, d vec) error { return ops.Copy(c, e, d, y) },
					func(c context.Context, s *compute.Stream, _ float64, y, d vec) error {
						return ops.CopyAsync(c, s, d, y)
					}
			},
		}
	})
}

// The operator and initial state are constructed/uploaded outside the
// measured interval. Each solve includes workspace allocation and cleanup.
func benchmarkRK45(b *testing.B, workload func(int) rk45Workload) {
	benchmarkRK45Sizes(b, []int{4, 4096, 65536}, workload)
}
func benchmarkRK45Sizes(b *testing.B, sizes []int, workload func(int) rk45Workload) {
	ctx := context.Background()
	for _, n := range sizes {
		b.Run(fmt.Sprintf("N%d", n), func(b *testing.B) {
			w := workload(n)
			o := ode.Options{Method: ode.RK45, Step: w.step, FinalOnly: true}
			verify := func(b *testing.B, got []float64) {
				b.Helper()
				if len(got) != len(w.expected) {
					b.Fatal("unexpected state size")
				}
				worst := 0.0
				for i, v := range got {
					diff := math.Abs(v - w.expected[i])
					if math.IsNaN(diff) || math.IsInf(diff, 0) {
						b.Fatalf("nonfinite solution at %d", i)
					}
					worst = max(worst, diff)
				}
				if worst > 5e-7 {
					b.Fatalf("maximum analytical-reference error: %g", worst)
				}
			}
			b.Run("Native", func(b *testing.B) {
				p := ode.Problem{Start: 0, End: 8 * w.step, Initial: w.initial, RHS: w.native}
				warm, err := ode.Solve(ctx, p, o)
				check(b, err)
				verify(b, warm.Y)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					_, err := ode.Solve(ctx, p, o)
					check(b, err)
				}
			})
			for _, mode := range []struct {
				name       string
				gpu, async bool
			}{
				{"ComputeCPU", false, false}, {"CUDA", true, false},
				{"ComputeCPUAsync", false, true}, {"CUDAAsync", true, true},
			} {
				b.Run(mode.name, func(b *testing.B) {
					e := open(b, mode.gpu)
					a := &arena{exec: e}
					b.Cleanup(func() { check(b, a.closeExcept(nil)) })
					v, err := allocVector[float64](ctx, a, n)
					check(b, err)
					check(b, write(ctx, v, w.initial))
					rhs, async := w.resident(b, e, mode.gpu)
					p := Problem{Start: 0, End: 8 * w.step, Initial: v, RHS: rhs}
					if mode.async {
						p.RHS = nil
						p.AsyncRHS = async
					}
					r, err := Solve(ctx, e, p, o)
					check(b, err)
					got, err := r.Download(ctx)
					check(b, err)
					verify(b, got)
					check(b, r.Close())
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						r, err := Solve(ctx, e, p, o)
						check(b, err)
						check(b, r.Close())
					}
				})
			}
		})
	}
}
