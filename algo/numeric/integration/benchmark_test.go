package integration

import (
	"context"
	"math"
	"testing"
)

func BenchmarkGaussianIntegral(b *testing.B) {
	ctx := context.Background()
	f := func(_ context.Context, x float64) (float64, error) { return math.Exp(-x * x), nil }
	for _, tc := range []struct {
		name  string
		solve func(context.Context, Function, float64, float64, Options) (Result, error)
	}{{"GaussKronrod", GaussKronrod}, {"AdaptiveSimpson", AdaptiveSimpson}, {"Romberg", Romberg}} {
		b.Run(tc.name, func(b *testing.B) {
			total := 0
			b.ReportAllocs()
			o := Options{AbsoluteTolerance: 1e-10, RelativeTolerance: 1e-10}
			for i := 0; i < b.N; i++ {
				r, e := tc.solve(ctx, f, 0, 4, o)
				if e != nil {
					b.Fatal(e)
				}
				total += r.Evaluations
			}
			b.ReportMetric(float64(total)/float64(b.N), "evals/op")
		})
	}
}
