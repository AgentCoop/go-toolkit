package direct

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"math/rand"
	"testing"

	"go-toolkit/ds/matrix/sparse/csc"
)

func cscMatrix[T Scalar](t *testing.T, a [][]T) (*csc.Pattern, []T) {
	t.Helper()
	n := len(a)
	var coords []csc.Coordinate
	var v []T
	for j := 0; j < n; j++ {
		for i := 0; i < n; i++ {
			if a[i][j] != 0 {
				coords = append(coords, csc.Coordinate{Row: i, Col: j})
				v = append(v, a[i][j])
			}
		}
	}
	p, err := csc.NewPattern(n, n, coords)
	if err != nil {
		t.Fatal(err)
	}
	return p, v
}
func TestSparsePivotAndRepeat(t *testing.T) {
	ctx := context.Background()
	a := [][]float64{{0, 2, 0, 1}, {1, 1, 1, 0}, {0, 1, 5, 0}, {3, 0, 0, 1}}
	p, v := cscMatrix(t, a)
	f, err := FactorSparse(ctx, p, v, SparseOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range [][]float64{{1, 2, -1, 3}, {-4, 2, 1, -1}} {
		b, err := SparseMultiply(p, v, want)
		if err != nil {
			t.Fatal(err)
		}
		x, err := f.Solve(ctx, b)
		if err != nil {
			t.Fatal(err)
		}
		for i, w := range want {
			if math.Abs(x[i]-w) > 1e-12 {
				t.Fatal(x, want)
			}
		}
	}
}
func TestSparseAgainstDense(t *testing.T) {
	ctx := context.Background()
	r := rand.New(rand.NewSource(42))
	for n := 1; n < 40; n++ {
		a := make([][]float64, n)
		flat := make([]float64, n*n)
		rhs := make([]float64, n)
		for i := range a {
			a[i] = flat[i*n : (i+1)*n]
			for j := range a[i] {
				if r.Float64() < .13 {
					a[i][j] = r.Float64() - .5
				}
			}
			a[i][i] += 2
			rhs[i] = r.Float64()
		}
		p, v := cscMatrix(t, a)
		x, err := SolveSparse(ctx, p, v, rhs, SparseOptions{})
		if err != nil {
			t.Fatal(err)
		}
		if err := SolveInPlace(ctx, n, flat, rhs); err != nil {
			t.Fatal(err)
		}
		for i, w := range rhs {
			if math.Abs(x[i]-w) > 1e-12 {
				t.Fatalf("n=%d %v != %v", n, x, rhs)
			}
		}
	}
}
func TestSparseComplex(t *testing.T) {
	ctx := context.Background()
	p, v := cscMatrix(t, [][]complex128{{0, 2 + 1i}, {1 - 1i, 3i}})
	want := []complex128{1 + 2i, 3 - 4i}
	b, _ := SparseMultiply(p, v, want)
	x, err := SolveSparse(ctx, p, v, b, SparseOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range want {
		if cmplx.Abs(x[i]-w) > 1e-12 {
			t.Fatal(x, want)
		}
	}
}
func TestSparseLimitsAndSingularity(t *testing.T) {
	ctx := context.Background()
	p, v := cscMatrix(t, [][]float64{{1, 1}, {2, 2}})
	if _, err := FactorSparse(ctx, p, v, SparseOptions{}); !errors.Is(err, ErrSingular) {
		t.Fatal(err)
	}
	if _, err := FactorSparse(ctx, p, v, SparseOptions{MaxEntries: 2}); !errors.Is(err, ErrFillLimit) {
		t.Fatal(err)
	}
	p, v = cscMatrix(t, [][]float64{{2, 1, 1}, {1, 2, 0}, {1, 0, 2}})
	if _, err := FactorSparse(ctx, p, v, SparseOptions{MaxEntries: 7}); !errors.Is(err, ErrFillLimit) {
		t.Fatal("fill not bounded", err)
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := FactorSparse(c, p, v, SparseOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
func TestSparseBandedLarge(t *testing.T) {
	const n = 10000
	var coords []csc.Coordinate
	var v []float64
	for col := 0; col < n; col++ {
		if col > 0 {
			coords = append(coords, csc.Coordinate{Row: col - 1, Col: col})
			v = append(v, -1)
		}
		coords = append(coords, csc.Coordinate{Row: col, Col: col})
		v = append(v, 4)
		if col+1 < n {
			coords = append(coords, csc.Coordinate{Row: col + 1, Col: col})
			v = append(v, -1)
		}
	}
	p, err := csc.NewPattern(n, n, coords)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float64, n)
	for i := range want {
		want[i] = 1
	}
	b, _ := SparseMultiply(p, v, want)
	f, err := FactorSparse(context.Background(), p, v, SparseOptions{MaxEntries: 3 * n})
	if err != nil {
		t.Fatal(err)
	}
	x, err := f.Solve(context.Background(), b)
	if err != nil {
		t.Fatal(err)
	}
	if f.NNZ() != 3*n-2 {
		t.Fatal(f.NNZ())
	}
	for i, w := range want {
		if math.Abs(x[i]-w) > 1e-12 {
			t.Fatal(i, x[i])
		}
	}
}
