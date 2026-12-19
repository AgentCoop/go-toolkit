package accelerated

import (
	"context"
	"math"
	"testing"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/compute"
	"go-toolkit/compute/view"
)

const robertsonStep = 1.0 / 32
const robertsonEnd = 1.0
const robertsonAbsTol = 1e-12
const robertsonRelTol = 1e-8
const robertsonReferenceTol = 5e-4

func robertsonRHS(_ context.Context, _ float64, y, d []float64) error {
	a, b, c := .04*y[0], 1e4*y[1]*y[2], 3e7*y[1]*y[1]
	d[0], d[1], d[2] = -a+b, a-b-c, c
	return nil
}
func robertsonJac(_ context.Context, _ float64, y, j []float64) error {
	b, c := 1e4*y[1], 1e4*y[2]
	d := 6e7 * y[1]
	copy(j, []float64{-.04, c, b, .04, -c - d, -b, 0, d, 0})
	return nil
}
func robertsonOptions() Options {
	return Options{Method: ode.BackwardEuler, Step: robertsonStep, AbsTol: robertsonAbsTol, RelTol: robertsonRelTol, FinalOnly: true}
}

func residentRobertson(t testing.TB, e *compute.Execution) (RHSFunc, JacobianFunc) {
	newVec := benchScratch(t, e)
	yz, yy := newVec(1), newVec(1)
	rhs, _ := benchCallbacks(func(q *benchQueue, y, d vec) {
		x, b, c := q.part(y, 0, 1), q.part(y, 1, 2), q.part(y, 2, 3)
		dx, dy, dz := q.part(d, 0, 1), q.part(d, 1, 2), q.part(d, 2, 3)
		q.mul(yz, b, c)
		q.mul(yy, b, b)
		q.lin(dx, []vec{x, yz}, []float64{-.04, 1e4})
		q.lin(dy, []vec{x, yz, yy}, []float64{.04, -1e4, -3e7})
		q.lin(dz, []vec{yy}, []float64{3e7})
	})
	jac := func(c context.Context, e *compute.Execution, _ float64, y vec, j view.Matrix[float64]) error {
		q := benchQueue{c: c, e: e}
		b, z := q.part(y, 1, 2), q.part(y, 2, 3)
		r0, err := j.Row(0)
		if err != nil {
			return err
		}
		r1, err := j.Row(1)
		if err != nil {
			return err
		}
		r2, err := j.Row(2)
		if err != nil {
			return err
		}
		q.fill(q.part(r0, 0, 1), -.04)
		q.lin(q.part(r0, 1, 2), []vec{z}, []float64{1e4})
		q.lin(q.part(r0, 2, 3), []vec{b}, []float64{1e4})
		q.fill(q.part(r1, 0, 1), .04)
		q.lin(q.part(r1, 1, 2), []vec{z, b}, []float64{-1e4, -6e7})
		q.lin(q.part(r1, 2, 3), []vec{b}, []float64{-1e4})
		q.fill(r2, 0)
		q.lin(q.part(r2, 1, 2), []vec{b}, []float64{6e7})
		return q.err
	}
	return rhs, jac
}
func verifyRobertson(t testing.TB, got, reference []float64) {
	t.Helper()
	near(t, got, reference, robertsonReferenceTol)
	if math.Abs(got[0]+got[1]+got[2]-1) > 1e-8 {
		t.Fatalf("mass conservation failed: %v", got)
	}
	for _, x := range got {
		if x < 0 || math.IsNaN(x) || math.IsInf(x, 0) {
			t.Fatalf("invalid concentration: %v", got)
		}
	}
}
func BenchmarkBackwardEulerRobertson(b *testing.B) {
	ctx := context.Background()
	initial := []float64{1, 0, 0}
	reference := referenceRK4(initial, robertsonEnd, 16384, robertsonRHS)
	o := robertsonOptions()
	b.Run("N3", func(b *testing.B) {
		b.Run("Native", func(b *testing.B) {
			p := ode.Problem{Start: 0, End: robertsonEnd, Initial: initial, RHS: robertsonRHS, Jacobian: robertsonJac}
			warm, err := ode.Solve(ctx, p, o)
			check(b, err)
			verifyRobertson(b, warm.Y, reference)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, err := ode.Solve(ctx, p, o)
				check(b, err)
			}
		})
		for _, gpu := range []bool{false, true} {
			name := "ComputeCPU"
			if gpu {
				name = "CUDA"
			}
			b.Run(name, func(b *testing.B) {
				e := open(b, gpu)
				newVec := benchScratch(b, e)
				v := newVec(3)
				check(b, write(ctx, v, initial))
				rhs, jac := residentRobertson(b, e)
				p := Problem{Start: 0, End: robertsonEnd, Initial: v, RHS: rhs, Jacobian: jac}
				r, err := Solve(ctx, e, p, o)
				check(b, err)
				got, err := r.Download(ctx)
				check(b, err)
				verifyRobertson(b, got, reference)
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
func TestRobertsonBenchmarkWorkload(t *testing.T) {
	ctx := context.Background()
	initial := []float64{1, 0, 0}
	o := robertsonOptions()
	ref := referenceRK4(initial, robertsonEnd, 16384, robertsonRHS)
	native, err := ode.Solve(ctx, ode.Problem{Start: 0, End: robertsonEnd, Initial: initial, RHS: robertsonRHS, Jacobian: robertsonJac}, o)
	check(t, err)
	verifyRobertson(t, native.Y, ref)
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := open(t, gpu)
			newVec := benchScratch(t, e)
			v := newVec(3)
			check(t, write(ctx, v, initial))
			rhs, jac := residentRobertson(t, e)
			r, err := Solve(ctx, e, Problem{Start: 0, End: robertsonEnd, Initial: v, RHS: rhs, Jacobian: jac}, o)
			check(t, err)
			got, err := r.Download(ctx)
			check(t, err)
			verifyRobertson(t, got, ref)
			near(t, got, native.Y, 1e-8)
			check(t, r.Close())
		})
	}
}
