package accelerated

import (
	"context"
	"math"
	"testing"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/view"
)

// Heat diffusion on an m by m interior grid, zero Dirichlet boundaries.
// Time is dimensionless (diffusivity/grid-spacing squared absorbed into t).
// The five-point discrete Laplacian uses canonical, sorted int32 CSR rows.
type heatProblem struct {
	offsets, indices          []int32
	values, initial, expected []float64
}

const heatStep = 1.0 / 16

func newHeatProblem(n int) heatProblem {
	m := int(math.Sqrt(float64(n)))
	if m < 2 || m*m != n {
		panic("heat benchmark needs a square interior grid")
	}
	p := heatProblem{
		offsets: make([]int32, n+1), indices: make([]int32, 0, 5*n-4*m),
		values: make([]float64, 0, 5*n-4*m), initial: make([]float64, n), expected: make([]float64, n),
	}
	angle := math.Pi / float64(2*(m+1))
	low, high := -8*math.Pow(math.Sin(angle), 2), -8*math.Pow(math.Cos(angle), 2)
	lowDecay, highDecay := math.Exp(low*8*heatStep), math.Exp(high*8*heatStep)
	appendEntry := func(col int, value float64) {
		p.indices = append(p.indices, int32(col))
		p.values = append(p.values, value)
	}
	for r := 0; r < m; r++ {
		for c := 0; c < m; c++ {
			i := r*m + c
			if r > 0 {
				appendEntry(i-m, 1)
			}
			if c > 0 {
				appendEntry(i-1, 1)
			}
			appendEntry(i, -4)
			if c+1 < m {
				appendEntry(i+1, 1)
			}
			if r+1 < m {
				appendEntry(i+m, 1)
			}
			p.offsets[i+1] = int32(len(p.indices))
			// Positive low-frequency temperature with a nontrivial checkerboard
			// mode. Both are discrete eigenmodes, giving an exact reference.
			base := math.Sin(math.Pi*float64(r+1)/float64(m+1)) * math.Sin(math.Pi*float64(c+1)/float64(m+1))
			fine := .25 * base
			if (r+c)%2 != 0 {
				fine = -fine
			}
			p.initial[i] = base + fine
			p.expected[i] = base*lowDecay + fine*highDecay
		}
	}
	return p
}
func (p heatProblem) rhs(ctx context.Context, _ float64, y, d []float64) error {
	for i := range d {
		if i%4096 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		v := 0.0
		for j := p.offsets[i]; j < p.offsets[i+1]; j++ {
			v += p.values[j] * y[p.indices[j]]
		}
		d[i] = v
	}
	return nil
}

func BenchmarkRK45HeatDiffusion(b *testing.B) {
	benchmarkRK45(b, heatWorkload)
}
func heatWorkload(n int) rk45Workload {
	p := newHeatProblem(n)
	return rk45Workload{
		initial: p.initial, expected: p.expected, step: heatStep, native: p.rhs,
		resident: func(t testing.TB, e *compute.Execution, gpu bool) (RHSFunc, AsyncRHSFunc) {
			ctx := context.Background()
			var matrix sparse.CSRMatrix[float64]
			if gpu {
				a, err := sparse.NewDeviceCSR(ctx, e, n, n, p.offsets, p.indices, p.values)
				check(t, err)
				t.Cleanup(func() { check(t, a.Close()) })
				matrix = a
			} else {
				v, err := view.NewCSR(e.Device(), n, n, p.offsets, p.indices, p.values)
				check(t, err)
				a, err := sparse.Host(v)
				check(t, err)
				matrix = a
			}
			ops := sparse.Float64()
			return func(c context.Context, e *compute.Execution, _ float64, y, d vec) error {
					return ops.SpMV(c, e, d, matrix, y, 1, 0)
				},
				func(c context.Context, s *compute.Stream, _ float64, y, d vec) error {
					return ops.SpMVAsync(c, s, d, matrix, y, 1, 0)
				}
		},
	}
}

func TestHeatDiffusionOperator(t *testing.T) {
	for _, m := range []int{2, 3, 8, 64} {
		p := newHeatProblem(m * m)
		if len(p.values) != 5*m*m-4*m {
			t.Fatal("incorrect CSR nonzero count")
		}
		d := make([]float64, len(p.initial))
		check(t, p.rhs(context.Background(), 0, p.initial, d))
		for r := 0; r < m; r++ {
			for c := 0; c < m; c++ {
				i := r*m + c
				direct := -4 * p.initial[i]
				if r > 0 {
					direct += p.initial[i-m]
				}
				if c > 0 {
					direct += p.initial[i-1]
				}
				if c+1 < m {
					direct += p.initial[i+1]
				}
				if r+1 < m {
					direct += p.initial[i+m]
				}
				if math.Abs(d[i]-direct) > 1e-14 {
					t.Fatalf("m=%d row=%d: CSR %g, stencil %g", m, i, d[i], direct)
				}
				if p.initial[i] <= 0 || p.expected[i] <= 0 {
					t.Fatal("nonpositive analytical temperature")
				}
			}
		}
	}
}

// Check the complete solve during ordinary go test, not only during benchmarks.
func TestHeatDiffusionBackends(t *testing.T) {
	ctx := context.Background()
	n := 64
	w := heatWorkload(n)
	o := ode.Options{Method: ode.RK45, Step: w.step, FinalOnly: true}
	p := ode.Problem{Start: 0, End: 8 * w.step, Initial: w.initial, RHS: w.native}
	native, err := ode.Solve(ctx, p, o)
	check(t, err)
	near(t, native.Y, w.expected, 5e-7)
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := open(t, gpu)
			storage := &arena{exec: e}
			t.Cleanup(func() { check(t, storage.closeExcept(nil)) })
			y, err := allocVector[float64](ctx, storage, n)
			check(t, err)
			check(t, write(ctx, y, w.initial))
			rhs, async := w.resident(t, e, gpu)
			for _, queued := range []bool{false, true} {
				p := Problem{Start: 0, End: 8 * w.step, Initial: y, RHS: rhs}
				if queued {
					p.RHS = nil
					p.AsyncRHS = async
				}
				r, err := Solve(ctx, e, p, o)
				check(t, err)
				got, err := r.Download(ctx)
				check(t, err)
				near(t, got, w.expected, 5e-7)
				near(t, got, native.Y, 1e-12)
				if r.Stats.Accepted != 8 {
					t.Fatalf("expected eight accepted steps: %+v", r.Stats)
				}
				check(t, r.Close())
			}
		})
	}
}
