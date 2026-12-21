package nonlinear

import (
	"context"
	"testing"
)

func BenchmarkNonlinearSystem(b *testing.B) {
	ctx := context.Background()
	f := func(_ context.Context, x, r []float64) error {
		r[0] = x[0]*x[0] + x[1] - 3
		r[1] = x[0] + x[1]*x[1] - 3
		return nil
	}
	j := func(_ context.Context, x, a []float64) error {
		a[0] = 2 * x[0]
		a[1] = 1
		a[2] = 1
		a[3] = 2 * x[1]
		return nil
	}
	b.Run("Newton", func(b *testing.B) {
		var w NewtonWorkspace
		count := 0
		x := []float64{1, 1}
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			x[0], x[1] = 1, 1
			s, e := w.Solve(ctx, x, f, j, nil, NewtonOptions{})
			if e != nil {
				b.Fatal(e)
			}
			count += s.LinearSolves
		}
		b.ReportMetric(float64(count)/float64(b.N), "linear-solves/op")
	})
	b.Run("Broyden", func(b *testing.B) {
		var w BroydenWorkspace
		count := 0
		x := []float64{1, 1}
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			x[0], x[1] = 1, 1
			s, e := w.Solve(ctx, x, f, j, nil, BroydenOptions{})
			if e != nil {
				b.Fatal(e)
			}
			count += s.LinearSolves
		}
		b.ReportMetric(float64(count)/float64(b.N), "linear-solves/op")
	})
}
