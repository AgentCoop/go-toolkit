package accelerated

import (
	"context"
	"math"
	"testing"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// A benchmark-local adapter runs exactly the same primitive sequence on
// the synchronous execution or the supplied stream. All scratch is resident.
type benchQueue struct {
	c   context.Context
	e   *compute.Execution
	s   *compute.Stream
	err error
}

func (q *benchQueue) do(sync func() error, async func() error) {
	if q.err != nil {
		return
	}
	if q.s == nil {
		q.err = sync()
	} else {
		q.err = async()
	}
}
func (q *benchQueue) part(v vec, lo, hi int) vec {
	if q.err != nil {
		return vec{}
	}
	var d vec
	d, q.err = v.Slice(lo, hi)
	return d
}
func (q *benchQueue) lin(d vec, x []vec, a []float64) {
	o := vector.Float64()
	q.do(func() error { return o.LinearCombination(q.c, q.e, d, x, a) }, func() error { return o.LinearCombinationAsync(q.c, q.s, d, x, a) })
}
func (q *benchQueue) fill(d vec, a float64) {
	o := vector.Float64()
	q.do(func() error { return o.Fill(q.c, q.e, d, a) }, func() error { return o.FillAsync(q.c, q.s, d, a) })
}
func (q *benchQueue) copy(d, x vec) {
	o := vector.Float64()
	q.do(func() error { return o.Copy(q.c, q.e, d, x) }, func() error { return o.CopyAsync(q.c, q.s, d, x) })
}
func (q *benchQueue) mul(d, x, y vec) {
	o := elementwise.Float64()
	q.do(func() error { return o.Mul(q.c, q.e, d, x, y) }, func() error { return o.MulAsync(q.c, q.s, d, x, y) })
}
func (q *benchQueue) pow(d, x vec, p float64) {
	o := elementwise.Float64()
	q.do(func() error { return o.Pow(q.c, q.e, d, x, p) }, func() error { return o.PowAsync(q.c, q.s, d, x, p) })
}
func (q *benchQueue) spmv(d vec, a sparse.CSRMatrix[float64], x vec, alpha float64) {
	o := sparse.Float64()
	q.do(func() error { return o.SpMV(q.c, q.e, d, a, x, alpha, 0) }, func() error { return o.SpMVAsync(q.c, q.s, d, a, x, alpha, 0) })
}
func (q *benchQueue) ger(a view.Matrix[float64], x, y vec, alpha float64) {
	o := linalg.Float64()
	q.do(func() error { return o.GER(q.c, q.e, a, x, y, alpha) }, func() error { return o.GERAsync(q.c, q.s, a, x, y, alpha) })
}
func (q *benchQueue) gemv(d vec, a view.Matrix[float64], x vec, alpha float64) {
	o := linalg.Float64()
	q.do(func() error { return o.GEMV(q.c, q.e, d, a, x, alpha, 0) }, func() error { return o.GEMVAsync(q.c, q.s, d, a, x, alpha, 0) })
}
func benchCallbacks(run func(*benchQueue, vec, vec)) (RHSFunc, AsyncRHSFunc) {
	return func(c context.Context, e *compute.Execution, _ float64, y, d vec) error {
			q := benchQueue{c: c, e: e}
			run(&q, y, d)
			return q.err
		}, func(c context.Context, s *compute.Stream, _ float64, y, d vec) error {
			q := benchQueue{c: c, e: s.Execution(), s: s}
			run(&q, y, d)
			return q.err
		}
}
func benchScratch(t testing.TB, e *compute.Execution) (makeVec func(int) vec) {
	a := &arena{exec: e}
	t.Cleanup(func() { check(t, a.closeExcept(nil)) })
	return func(n int) vec { v, err := allocVector[float64](context.Background(), a, n); check(t, err); return v }
}
func benchCSR(t testing.TB, e *compute.Execution, gpu bool, n int, off, idx []int32, val []float64) sparse.CSRMatrix[float64] {
	if gpu {
		a, err := sparse.NewDeviceCSR(context.Background(), e, n, n, off, idx, val)
		check(t, err)
		t.Cleanup(func() { check(t, a.Close()) })
		return a
	}
	v, err := view.NewCSR(e.Device(), n, n, off, idx, val)
	check(t, err)
	a, err := sparse.Host(v)
	check(t, err)
	return a
}
func benchConstant(t testing.TB, e *compute.Execution, newVec func(int) vec, n int, value float64) vec {
	v := newVec(n)
	check(t, vector.Float64().Fill(context.Background(), e, v, value))
	return v
}

// Independent classical RK4 implementation with a much finer fixed step.
// Reference computation is outside timing and does not use compute or ode.Solve.
func referenceRK4(initial []float64, end float64, steps int, rhs ode.RHSFunc) []float64 {
	n := len(initial)
	y := append([]float64(nil), initial...)
	a, b, c, d, tmp := make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n)
	h := end / float64(steps)
	ctx := context.Background()
	eval := func(t float64, x, k []float64) {
		if err := rhs(ctx, t, x, k); err != nil {
			panic(err)
		}
	}
	for i := 0; i < steps; i++ {
		t := float64(i) * h
		eval(t, y, a)
		for j := range y {
			tmp[j] = y[j] + h*a[j]/2
		}
		eval(t+h/2, tmp, b)
		for j := range y {
			tmp[j] = y[j] + h*b[j]/2
		}
		eval(t+h/2, tmp, c)
		for j := range y {
			tmp[j] = y[j] + h*c[j]
		}
		eval(t+h, tmp, d)
		for j := range y {
			y[j] += h * (a[j] + 2*b[j] + 2*c[j] + d[j]) / 6
		}
	}
	return y
}

const lorenzStep = 1.0 / 128

func lorenzWorkload(n int) rk45Workload {
	m := n / 3
	initial := make([]float64, n)
	for i := 0; i < m; i++ {
		initial[i] = 1 + .1*float64(i%17)/16
		initial[m+i] = 1 + .1*float64(i%11)/10
		initial[2*m+i] = 1 + .1*float64(i%7)/6
	}
	rhs := func(_ context.Context, _ float64, y, d []float64) error {
		for i := 0; i < m; i++ {
			x, v, z := y[i], y[m+i], y[2*m+i]
			d[i] = 10 * (v - x)
			d[m+i] = x*(28-z) - v
			d[2*m+i] = x*v - (8.0/3)*z
		}
		return nil
	}
	return rk45Workload{initial: initial, expected: referenceRK4(initial, 8*lorenzStep, 256, rhs), step: lorenzStep, native: rhs,
		resident: func(t testing.TB, e *compute.Execution, _ bool) (RHSFunc, AsyncRHSFunc) {
			newVec := benchScratch(t, e)
			tmp := newVec(m)
			rho := benchConstant(t, e, newVec, m, 28)
			return benchCallbacks(func(q *benchQueue, y, d vec) {
				x, v, z := q.part(y, 0, m), q.part(y, m, 2*m), q.part(y, 2*m, 3*m)
				dx, dy, dz := q.part(d, 0, m), q.part(d, m, 2*m), q.part(d, 2*m, 3*m)
				q.lin(dx, []vec{v, x}, []float64{10, -10})
				q.lin(tmp, []vec{rho, z}, []float64{1, -1})
				q.mul(dy, x, tmp)
				q.lin(dy, []vec{dy, v}, []float64{1, -1})
				q.mul(dz, x, v)
				q.lin(dz, []vec{dz, z}, []float64{1, -8.0 / 3})
			})
		},
	}
}
func BenchmarkRK45Lorenz(b *testing.B) { benchmarkRK45Sizes(b, []int{3, 3072, 49152}, lorenzWorkload) }

const reactionStep = .125
const reactionDu = .16
const reactionDv = .08
const reactionFeed = .035
const reactionKill = .065

func reactionWorkload(n int) rk45Workload {
	m := int(math.Sqrt(float64(n / 2)))
	cells := m * m
	// Periodic grid; m>=4 so four neighbors are distinct. Canonical sorted rows.
	off := make([]int32, cells+1)
	idx := make([]int32, 0, 5*cells)
	val := make([]float64, 0, 5*cells)
	initial := make([]float64, n)
	for r := 0; r < m; r++ {
		for c := 0; c < m; c++ {
			i := r*m + c
			cols := [5]int{((r+m-1)%m)*m + c, r*m + (c+m-1)%m, i, r*m + (c+1)%m, ((r+1)%m)*m + c}
			// insertion sort of five neighbors, deterministic ordering
			for j := 1; j < 5; j++ {
				for k := j; k > 0 && cols[k] < cols[k-1]; k-- {
					cols[k], cols[k-1] = cols[k-1], cols[k]
				}
			}
			for _, j := range cols {
				idx = append(idx, int32(j))
				v := 1.0
				if j == i {
					v = -4
				}
				val = append(val, v)
			}
			off[i+1] = int32(len(idx))
			initial[i] = 1
			if r >= m/4 && r < 3*m/4 && c >= m/4 && c < 3*m/4 {
				initial[i] = .5
				initial[cells+i] = .25
			}
		}
	}
	rhs := func(_ context.Context, _ float64, y, d []float64) error {
		for i := 0; i < cells; i++ {
			lu, lv := 0., 0.
			for j := off[i]; j < off[i+1]; j++ {
				k := int(idx[j])
				lu += val[j] * y[k]
				lv += val[j] * y[cells+k]
			}
			u, v := y[i], y[cells+i]
			uvv := u * v * v
			d[i] = reactionDu*lu - uvv + reactionFeed*(1-u)
			d[cells+i] = reactionDv*lv + uvv - (reactionFeed+reactionKill)*v
		}
		return nil
	}
	return rk45Workload{initial: initial, expected: referenceRK4(initial, 8*reactionStep, 128, rhs), step: reactionStep, native: rhs,
		resident: func(t testing.TB, e *compute.Execution, gpu bool) (RHSFunc, AsyncRHSFunc) {
			a := benchCSR(t, e, gpu, cells, off, idx, val)
			newVec := benchScratch(t, e)
			uvv := newVec(cells)
			ones := benchConstant(t, e, newVec, cells, 1)
			return benchCallbacks(func(q *benchQueue, y, d vec) {
				u, v := q.part(y, 0, cells), q.part(y, cells, n)
				du, dv := q.part(d, 0, cells), q.part(d, cells, n)
				q.mul(uvv, u, v)
				q.mul(uvv, uvv, v)
				q.spmv(du, a, u, reactionDu)
				q.spmv(dv, a, v, reactionDv)
				q.lin(du, []vec{du, uvv, u, ones}, []float64{1, -1, -reactionFeed, reactionFeed})
				q.lin(dv, []vec{dv, uvv, v}, []float64{1, 1, -(reactionFeed + reactionKill)})
			})
		},
	}
}
func BenchmarkRK45ReactionDiffusion(b *testing.B) {
	benchmarkRK45Sizes(b, []int{32, 8192, 32768}, reactionWorkload)
}

// Softened equal-mass planar gravity. A rotating regular polygon is an exact
// solution by symmetry, but all backends evaluate the full O(m^2) force.
const nbodyStep = 1.0 / 64
const nbodySoftening = .1

func nbodyWorkload(n int) rk45Workload {
	m := n / 4
	mass := 1 / float64(m)
	omega2 := 0.
	for j := 1; j < m; j++ {
		delta := 2 * math.Pi * float64(j) / float64(m)
		a := 1 - math.Cos(delta)
		omega2 += mass * a / math.Pow(2*a+nbodySoftening*nbodySoftening, 1.5)
	}
	omega := math.Sqrt(omega2)
	initial, expected := make([]float64, n), make([]float64, n)
	for i := 0; i < m; i++ {
		a := 2 * math.Pi * float64(i) / float64(m)
		for _, pair := range []struct {
			v     []float64
			phase float64
		}{{initial, a}, {expected, a + omega*8*nbodyStep}} {
			x, y := math.Cos(pair.phase), math.Sin(pair.phase)
			pair.v[i], pair.v[m+i], pair.v[2*m+i], pair.v[3*m+i] = x, y, -omega*y, omega*x
		}
	}
	rhs := func(_ context.Context, _ float64, y, d []float64) error {
		copy(d[:2*m], y[2*m:])
		for i := 0; i < m; i++ {
			ax, ay := 0., 0.
			for j := 0; j < m; j++ {
				dx, dy := y[j]-y[i], y[m+j]-y[m+i]
				inv := mass / math.Pow(dx*dx+dy*dy+nbodySoftening*nbodySoftening, 1.5)
				ax += dx * inv
				ay += dy * inv
			}
			d[2*m+i], d[3*m+i] = ax, ay
		}
		return nil
	}
	return rk45Workload{initial: initial, expected: expected, step: nbodyStep, native: rhs,
		resident: func(t testing.TB, e *compute.Execution, _ bool) (RHSFunc, AsyncRHSFunc) {
			newVec := benchScratch(t, e)
			ones := benchConstant(t, e, newVec, m, 1)
			dx, dy, r2, tmp := newVec(m*m), newVec(m*m), newVec(m*m), newVec(m*m)
			eps := benchConstant(t, e, newVec, m*m, nbodySoftening*nbodySoftening)
			mx, err := matrix(dx, m, m)
			check(t, err)
			my, err := matrix(dy, m, m)
			check(t, err)
			return benchCallbacks(func(q *benchQueue, y, d vec) {
				x, v := q.part(y, 0, m), q.part(y, m, 2*m)
				vel := q.part(y, 2*m, 4*m)
				pos := q.part(d, 0, 2*m)
				ax, ay := q.part(d, 2*m, 3*m), q.part(d, 3*m, 4*m)
				q.copy(pos, vel)
				q.fill(dx, 0)
				q.ger(mx, ones, x, 1)
				q.ger(mx, x, ones, -1)
				q.fill(dy, 0)
				q.ger(my, ones, v, 1)
				q.ger(my, v, ones, -1)
				q.mul(r2, dx, dx)
				q.mul(tmp, dy, dy)
				q.lin(r2, []vec{r2, tmp, eps}, []float64{1, 1, 1})
				q.pow(r2, r2, -1.5)
				q.mul(dx, dx, r2)
				q.mul(dy, dy, r2)
				q.gemv(ax, mx, ones, mass)
				q.gemv(ay, my, ones, mass)
			})
		},
	}
}
func BenchmarkRK45NBody(b *testing.B) { benchmarkRK45Sizes(b, []int{32, 256, 1024}, nbodyWorkload) }

func TestCoupledBenchmarkWorkloads(t *testing.T) {
	ctx := context.Background()
	for _, w := range []struct {
		name string
		n    int
		make func(int) rk45Workload
	}{{"Lorenz", 12, lorenzWorkload}, {"ReactionDiffusion", 32, reactionWorkload}, {"NBody", 32, nbodyWorkload}} {
		t.Run(w.name, func(t *testing.T) {
			p := w.make(w.n)
			o := ode.Options{Method: ode.RK45, Step: p.step, FinalOnly: true}
			native, err := ode.Solve(ctx, ode.Problem{Start: 0, End: 8 * p.step, Initial: p.initial, RHS: p.native}, o)
			check(t, err)
			near(t, native.Y, p.expected, 5e-7)
			for _, gpu := range []bool{false, true} {
				name := "CPU"
				if gpu {
					name = "CUDA"
				}
				t.Run(name, func(t *testing.T) {
					e := open(t, gpu)
					newVec := benchScratch(t, e)
					v := newVec(w.n)
					check(t, write(ctx, v, p.initial))
					rhs, async := p.resident(t, e, gpu)
					for _, queued := range []bool{false, true} {
						problem := Problem{Start: 0, End: 8 * p.step, Initial: v, RHS: rhs}
						if queued {
							problem.RHS = nil
							problem.AsyncRHS = async
						}
						r, err := Solve(ctx, e, problem, o)
						check(t, err)
						got, err := r.Download(ctx)
						check(t, err)
						near(t, got, p.expected, 5e-7)
						near(t, got, native.Y, 1e-10)
						check(t, r.Close())
					}
				})
			}
		})
	}
}
