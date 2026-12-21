package direct

import (
	"context"
	"errors"
	"go-toolkit/algo/numeric/linalg/ordering"
	"go-toolkit/ds/matrix/permutation"
	"go-toolkit/ds/matrix/sparse/csc"
	"math"
	"math/cmplx"
	"math/rand"
	"slices"
	"testing"
)

func testRHS(a [][]complex128, x []complex128, mode Transpose) []complex128 {
	out := make([]complex128, len(x))
	for i := range a {
		for j := range a[i] {
			v := a[i][j]
			if mode == NoTranspose {
				out[i] += v * x[j]
			} else {
				if mode == ConjugateTransposed {
					v = cmplx.Conj(v)
				}
				out[j] += v * x[i]
			}
		}
	}
	return out
}
func TestFactorsAllOrientations(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewSource(33))
	for n := 1; n < 14; n++ {
		dense := make([]complex128, n*n)
		a := make([][]complex128, n)
		want := make([]complex128, n)
		for i := 0; i < n; i++ {
			a[i] = dense[i*n : (i+1)*n]
			for j := 0; j < n; j++ {
				if rng.Intn(3) == 0 {
					a[i][j] = complex(rng.Float64()-.5, rng.Float64()-.5)
				}
			}
			a[i][(i+1)%n] += 4 + 1i
			want[i] = complex(rng.Float64(), rng.Float64())
		}
		p, v := cscMatrix(t, a)
		df, err := FactorDense(ctx, n, dense)
		if err != nil {
			t.Fatal(err)
		}
		sf, err := FactorSparse(ctx, p, v, SparseOptions{})
		if err != nil {
			t.Fatal(err)
		}
		factors := []Factor[complex128]{df, sf}
		for _, method := range []ordering.Method{ordering.Natural, ordering.RCM, ordering.MinimumDegree, ordering.ColumnMinimumDegree, ordering.BlockTriangular} {
			plan, err := ordering.Analyze(ctx, p, ordering.Options{Method: method})
			if err != nil {
				t.Fatal(err)
			}
			f, err := FactorSparseAnalyzed(ctx, plan, v, SparseOptions{})
			if err != nil {
				t.Fatal(err)
			}
			factors = append(factors, f)
		}
		r := permutation.Identity(n).Indices()
		slices.Reverse(r)
		rp, _ := permutation.New(r)
		plan, err := ordering.WithPermutation(ctx, p, rp, permutation.Identity(n))
		if err != nil {
			t.Fatal(err)
		}
		f, err := FactorSparseAnalyzed(ctx, plan, v, SparseOptions{})
		if err != nil {
			t.Fatal(err)
		}
		factors = append(factors, f)
		for _, fac := range factors {
			for _, mode := range []Transpose{NoTranspose, Transposed, ConjugateTransposed} {
				b := testRHS(a, want, mode)
				copyB := slices.Clone(b)
				got, err := Solve(ctx, fac, b, mode)
				if err != nil {
					t.Fatal(err)
				}
				for i, w := range want {
					if cmplx.Abs(got[i]-w) > 1e-10 {
						t.Fatalf("%T %d %v %v", fac, mode, got, want)
					}
				}
				if !slices.Equal(b, copyB) {
					t.Fatal("rhs mutated")
				}
				multi := make([]complex128, n*2)
				for i, v := range b {
					multi[2*i] = v
					multi[2*i+1] = 2 * v
				}
				sol, err := SolveMultiple(ctx, fac, multi, 2, mode)
				if err != nil {
					t.Fatal(err)
				}
				for i, w := range want {
					if cmplx.Abs(sol[2*i]-w) > 1e-10 || cmplx.Abs(sol[2*i+1]-2*w) > 1e-10 {
						t.Fatal("multiple", sol, want)
					}
				}
			}
		}
	}
}
func TestDenseOwnershipAndErrors(t *testing.T) {
	ctx := context.Background()
	a := []float64{0, 1, 2, 3}
	f, err := FactorDense(ctx, 2, a)
	if err != nil {
		t.Fatal(err)
	}
	clear(a)
	packed := f.Packed()
	clear(packed)
	p := f.Pivots()
	clear(p)
	x, err := f.Solve(ctx, []float64{2, 8})
	if err != nil || !slices.Equal(x, []float64{1, 2}) {
		t.Fatal(x, err)
	}
	if _, err := FactorDense(ctx, 2, []float64{1, 2, 2, 4}); !errors.Is(err, ErrSingular) {
		t.Fatal(err)
	}
	if _, err := f.Solve(ctx, []float64{math.NaN(), 1}); !errors.Is(err, ErrNonFinite) {
		t.Fatal(err)
	}
	cancelCtx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := f.SolveTranspose(cancelCtx, []float64{2, 8}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
func TestPlanReuseDifferentPivots(t *testing.T) {
	ctx := context.Background()
	p, _ := csc.NewPattern(2, 2, []csc.Coordinate{{Row: 0, Col: 0}, {Row: 1, Col: 0}, {Row: 0, Col: 1}, {Row: 1, Col: 1}})
	plan, err := ordering.Analyze(ctx, p, ordering.Options{Method: ordering.MinimumDegree})
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range [][]float64{{0, 2, 3, 4}, {5, 1, 1, 0}, {1, 4, 1, 5}} {
		b, _ := SparseMultiply(p, v, []float64{1, 2})
		f, err := FactorSparseAnalyzed(ctx, plan, v, SparseOptions{})
		if err != nil {
			t.Fatal(err)
		}
		clear(v)
		x, err := f.Solve(ctx, b)
		if err != nil || math.Abs(x[0]-1) > 1e-12 || math.Abs(x[1]-2) > 1e-12 {
			t.Fatal(x, err)
		}
	}
}
func BenchmarkStarFactor(b *testing.B) {
	const n = 250
	coords := make([]csc.Coordinate, 0, 3*n)
	for i := 0; i < n; i++ {
		coords = append(coords, csc.Coordinate{Row: i, Col: i})
		if i > 0 {
			coords = append(coords, csc.Coordinate{Row: i, Col: 0}, csc.Coordinate{Row: 0, Col: i})
		}
	}
	p, _ := csc.NewPattern(n, n, coords)
	v := make([]float64, p.NNZ())
	cp, ri := p.ColumnPointers(), p.RowIndices()
	for j := 0; j < n; j++ {
		for k := cp[j]; k < cp[j+1]; k++ {
			v[k] = 1
			if j == ri[k] {
				v[k] = n + 1
			}
		}
	}
	benchmarkOrderedFactor(b, p, v)
}

func BenchmarkGridFactor(b *testing.B) {
	const side = 20
	const n = side * side
	coords := make([]csc.Coordinate, 0, 5*n)
	for i := 0; i < n; i++ {
		coords = append(coords, csc.Coordinate{Row: i, Col: i})
		if i%side > 0 {
			coords = append(coords, csc.Coordinate{Row: i - 1, Col: i})
		}
		if i%side < side-1 {
			coords = append(coords, csc.Coordinate{Row: i + 1, Col: i})
		}
		if i >= side {
			coords = append(coords, csc.Coordinate{Row: i - side, Col: i})
		}
		if i < n-side {
			coords = append(coords, csc.Coordinate{Row: i + side, Col: i})
		}
	}
	p, _ := csc.NewPattern(n, n, coords)
	cp, ri := p.ColumnPointers(), p.RowIndices()
	v := make([]float64, p.NNZ())
	for j := 0; j < n; j++ {
		for k := cp[j]; k < cp[j+1]; k++ {
			v[k] = -1
			if ri[k] == j {
				v[k] = 4
			}
		}
	}
	benchmarkOrderedFactor(b, p, v)
}
func benchmarkOrderedFactor(b *testing.B, p *csc.Pattern, v []float64) {
	ctx := context.Background()
	for _, method := range []ordering.Method{ordering.Natural, ordering.MinimumDegree} {
		b.Run(method.String(), func(b *testing.B) {
			plan, err := ordering.Analyze(ctx, p, ordering.Options{Method: method})
			if err != nil {
				b.Fatal(err)
			}
			f, err := FactorSparseAnalyzed(ctx, plan, v, SparseOptions{})
			if err != nil {
				b.Fatal(err)
			}
			nnz := f.NNZ()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := FactorSparseAnalyzed(ctx, plan, v, SparseOptions{}); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(nnz), "factor_entries")
		})
	}
}
