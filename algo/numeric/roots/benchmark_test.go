package roots

import (
	"context"
	"math"
	"testing"
)

func BenchmarkCosineFixedPoint(b *testing.B) {
	ctx := context.Background()
	f := func(_ context.Context, x float64) (float64, error) { return math.Cos(x) - x, nil }
	for _, tc := range []struct {
		name  string
		solve func(context.Context, Function, float64, float64, Options) (Result, error)
	}{{"Bisection", Bisection}, {"Brent", Brent}} {
		b.Run(tc.name, func(b *testing.B) {
			total := 0
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				r, e := tc.solve(ctx, f, 0, 1, Options{})
				if e != nil {
					b.Fatal(e)
				}
				total += r.Evaluations
			}
			b.ReportMetric(float64(total)/float64(b.N), "evals/op")
		})
	}
}
