package ordering

import (
	"context"
	"errors"
	"go-toolkit/ds/matrix/sparse/csc"
	"math/rand"
	"slices"
	"testing"
)

func star(t testing.TB, n int) *csc.Pattern {
	coords := make([]csc.Coordinate, 0, 3*n)
	for i := 0; i < n; i++ {
		coords = append(coords, csc.Coordinate{Row: i, Col: i})
		if i > 0 {
			coords = append(coords, csc.Coordinate{Row: i, Col: 0}, csc.Coordinate{Row: 0, Col: i})
		}
	}
	p, err := csc.NewPattern(n, n, coords)
	if err != nil {
		t.Fatal(err)
	}
	return p
}
func TestOrdering(t *testing.T) {
	ctx := context.Background()
	p := star(t, 18)
	natural, err := Analyze(ctx, p, Options{})
	if err != nil {
		t.Fatal(err)
	}
	for _, method := range []Method{RCM, MinimumDegree, ColumnMinimumDegree, BlockTriangular} {
		plan, err := Analyze(ctx, p, Options{Method: method})
		if err != nil {
			t.Fatal(err)
		}
		repeat, err := Analyze(ctx, p, Options{Method: method})
		if err != nil || !slices.Equal(plan.Cols().Indices(), repeat.Cols().Indices()) {
			t.Fatal("nondeterministic", err)
		}
		if method == MinimumDegree && plan.Stats().FactorNNZ >= natural.Stats().FactorNNZ {
			t.Fatal(plan.Stats(), natural.Stats())
		}
		for i, parent := range plan.EliminationTree() {
			if parent != -1 && parent <= i {
				t.Fatal(i, parent)
			}
		}
		values := make([]int, p.NNZ())
		for i := range values {
			values[i] = i + 1
		}
		v, err := PermuteValues(plan, values)
		if err != nil {
			t.Fatal(err)
		}
		cp, ri := p.ColumnPointers(), p.RowIndices()
		r, c := plan.Rows().Inverse(), plan.Cols().Inverse()
		for j := 0; j < p.Cols(); j++ {
			for k := cp[j]; k < cp[j+1]; k++ {
				pos, ok := plan.Pattern().Slot(r.At(ri[k]), c.At(j))
				if !ok || v[pos] != values[k] {
					t.Fatal("invalid remap")
				}
			}
		}
		if plan.Pattern().NNZ() != p.NNZ() {
			t.Fatal("pattern changed")
		}
	}
	if _, err := Analyze(ctx, p, Options{Method: MinimumDegree, MaxEdges: 2}); !errors.Is(err, ErrFillLimit) {
		t.Fatal(err)
	}
	ctx2, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := Analyze(ctx2, p, Options{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
func TestBlockTriangular(t *testing.T) {
	ctx := context.Background()
	// Scrambled diagonal, two strongly connected 2x2 diagonal blocks and coupling.
	coords := []csc.Coordinate{{Row: 3, Col: 2}, {Row: 3, Col: 0}, {Row: 1, Col: 0}, {Row: 1, Col: 2}, {Row: 0, Col: 1}, {Row: 0, Col: 3}, {Row: 2, Col: 1}, {Row: 2, Col: 3}, {Row: 3, Col: 1}}
	p, _ := csc.NewPattern(4, 4, coords)
	rank, err := StructuralRank(ctx, p)
	if err != nil || rank != 4 {
		t.Fatal(rank, err)
	}
	plan, err := Analyze(ctx, p, Options{Method: BlockTriangular})
	if err != nil {
		t.Fatal(err)
	}
	want := []int{0, 2, 4}
	if !slices.Equal(plan.BlockOffsets(), want) {
		t.Fatal(plan.BlockOffsets())
	}
	for i := 0; i < 4; i++ {
		if _, ok := plan.Pattern().Slot(i, i); !ok {
			t.Fatal("unmatched diagonal", i)
		}
	}
	for i := 2; i < 4; i++ {
		for j := 0; j < 2; j++ {
			if _, ok := plan.Pattern().Slot(i, j); ok {
				t.Fatal("not upper triangular")
			}
		}
	}
	deficient, _ := csc.NewPattern(3, 3, []csc.Coordinate{{Row: 0, Col: 0}, {Row: 0, Col: 1}, {Row: 1, Col: 2}})
	if rank, err := StructuralRank(ctx, deficient); err != nil || rank != 2 {
		t.Fatal(rank, err)
	}
	if _, err := Analyze(ctx, deficient, Options{Method: BlockTriangular}); !errors.Is(err, ErrStructurallySingular) {
		t.Fatal(err)
	}
	// Requires augmenting path: col0 can match row0/1, col1 only row0.
	aug, _ := csc.NewPattern(2, 2, []csc.Coordinate{{Row: 0, Col: 0}, {Row: 1, Col: 0}, {Row: 0, Col: 1}})
	if rank, err := StructuralRank(ctx, aug); rank != 2 || err != nil {
		t.Fatal(rank, err)
	}
}

// Compare the structural rank with exhaustive matching on tiny random matrices.
func TestMatchingAgainstBruteForce(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewSource(42))
	for m := 1; m <= 5; m++ {
		for n := 1; n <= 5; n++ {
			for trial := 0; trial < 20; trial++ {
				coords := []csc.Coordinate{}
				adj := make([][]int, n)
				for j := 0; j < n; j++ {
					for i := 0; i < m; i++ {
						if rng.Intn(3) == 0 {
							coords = append(coords, csc.Coordinate{Row: i, Col: j})
							adj[j] = append(adj[j], i)
						}
					}
				}
				var brute func(int, int) int
				brute = func(j, used int) int {
					if j == n {
						return 0
					}
					best := brute(j+1, used)
					for _, i := range adj[j] {
						if used&(1<<i) == 0 {
							best = max(best, 1+brute(j+1, used|(1<<i)))
						}
					}
					return best
				}
				p, _ := csc.NewPattern(m, n, coords)
				rank, err := StructuralRank(ctx, p)
				if err != nil || rank != brute(0, 0) {
					t.Fatal(m, n, coords, rank, err)
				}
			}
		}
	}
}
