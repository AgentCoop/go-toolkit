package vector_test

import (
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"testing"
)

func TestPreparedExtra(t *testing.T) {
	_, d, e := runtimeWith(t, cpu.KernelsWithWorkers(1))
	o := vector.Float64()
	x := must(view.NewVector(d, []float64{1, 2, 3}))
	y := must(view.NewVector(d, make([]float64, 3)))
	fill := must(o.PrepareFill(ctx, e, x))
	copyOp := must(o.PrepareCopy(ctx, e, y, x))
	finite := must(reduction.Float64().PrepareAllFinite(ctx, e, y))
	check(t, fill.Run(ctx, 2), nil)
	check(t, copyOp.Run(ctx), nil)
	if y.At(1) != 2 || !must(finite.Run(ctx)) {
		t.Fatal("bad prepared result")
	}
	s := must(e.NewStream(ctx))
	defer s.Close()
	check(t, fill.Submit(ctx, s, 3), nil)
	check(t, copyOp.Submit(ctx, s), nil)
	check(t, s.Synchronize(ctx), nil)
	if y.At(1) != 3 {
		t.Fatal("prepared stream order")
	}
	allocs := testing.AllocsPerRun(100, func() {
		if ok, err := finite.Run(ctx); err != nil || !ok {
			panic("finite")
		}
	})
	if allocs != 0 {
		t.Errorf("prepared finite allocations = %g, want zero", allocs)
	}
}
func BenchmarkPreparedPhase1(b *testing.B) {
	_, d, e := runtimeWith(b, cpu.KernelsWithWorkers(1))
	o := vector.Float64()
	red := reduction.Float64()
	x := must(view.NewVector(d, make([]float64, 16)))
	y := must(view.NewVector(d, make([]float64, 16)))
	fill := must(o.PrepareFill(ctx, e, x))
	copyOp := must(o.PrepareCopy(ctx, e, y, x))
	finite := must(red.PrepareAllFinite(ctx, e, x))
	combination := must(o.PrepareLinearCombination(ctx, e, y, []view.Vector[float64]{x, y}))
	coeff := []float64{1, 1}
	for _, tc := range []struct {
		name string
		fn   func() error
	}{
		{"Fill", func() error { return o.Fill(ctx, e, x, 1) }}, {"PreparedFill", func() error { return fill.Run(ctx, 1) }},
		{"Copy", func() error { return o.Copy(ctx, e, y, x) }}, {"PreparedCopy", func() error { return copyOp.Run(ctx) }},
		{"AllFinite", func() error { _, err := red.AllFinite(ctx, e, x); return err }}, {"PreparedAllFinite", func() error { _, err := finite.Run(ctx); return err }},
		{"PreparedCombination", func() error { return combination.Run(ctx, coeff) }},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if err := tc.fn(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
