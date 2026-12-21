package direct

import (
	"context"
	"errors"
	"math/cmplx"
	"math/rand"
	"testing"
)

func TestTridiagonalPivoted(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewSource(24))
	for n := 1; n < 40; n++ {
		for trial := 0; trial < 10; trial++ {
			d, l, u := make([]complex128, n), make([]complex128, n-1), make([]complex128, n-1)
			a := make([][]complex128, n)
			x := make([]complex128, n)
			for i := 0; i < n; i++ {
				a[i] = make([]complex128, n)
				d[i] = complex(rng.Float64()-.5, rng.Float64())
				a[i][i] = d[i]
				x[i] = complex(rng.Float64(), rng.Float64())
			}
			for i := 0; i < n-1; i++ {
				l[i] = complex(rng.Float64(), rng.Float64())
				u[i] = complex(rng.Float64(), rng.Float64())
				a[i+1][i] = l[i]
				a[i][i+1] = u[i]
			}
			if n > 1 && trial == 0 {
				d[0] = 0
				a[0][0] = 0
			}
			f, err := FactorTridiagonal(ctx, l, d, u)
			if err != nil {
				t.Fatal(err)
			}
			for _, mode := range []Transpose{NoTranspose, Transposed, ConjugateTransposed} {
				b := testRHS(a, x, mode)
				got, err := Solve(ctx, f, b, mode)
				if err != nil {
					t.Fatal(err)
				}
				for i, w := range x {
					if cmplx.Abs(got[i]-w) > 1e-10 {
						t.Fatal(n, mode, got, x)
					}
				}
			}
		}
	}
	if _, err := FactorTridiagonal(ctx, []float64{0}, []float64{0, 1}, []float64{1}); !errors.Is(err, ErrSingular) {
		t.Fatal(err)
	}
}
