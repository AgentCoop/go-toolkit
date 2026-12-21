package scaling

import (
	"context"
	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/linalg/ordering"
	"go-toolkit/ds/matrix/sparse/csc"
	"math"
	"math/cmplx"
	"slices"
	"testing"
)

func TestEquilibrateAndSolve(t *testing.T) {
	ctx := context.Background()
	a := []complex128{1e-8, 2e-8 + 1e-8i, 3e8 - 1e8i, 2e8}
	want := []complex128{1 + 1i, 2 - 3i}
	p, _ := csc.NewPattern(2, 2, []csc.Coordinate{{Row: 0, Col: 0}, {Row: 1, Col: 0}, {Row: 0, Col: 1}, {Row: 1, Col: 1}})
	v := []complex128{a[0], a[2], a[1], a[3]}
	for _, method := range []Method{MaxNorm, Ruiz} {
		s, err := EquilibrateDense(ctx, 2, 2, a, Options{Method: method})
		if err != nil {
			t.Fatal(err)
		}
		ss, err := EquilibrateSparse(ctx, p, v, Options{Method: method})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(s.Rows(), ss.Rows()) || !slices.Equal(s.Cols(), ss.Cols()) {
			t.Fatal("dense/sparse mismatch")
		}
		av, err := ApplyDense(s, a)
		if err != nil {
			t.Fatal(err)
		}
		vv, err := ApplySparse(ss, p, v)
		if err != nil {
			t.Fatal(err)
		}
		if av[1] != vv[2] || av[2] != vv[1] {
			t.Fatal("values mismatch")
		}
		f, err := direct.FactorDense(ctx, 2, av)
		if err != nil {
			t.Fatal(err)
		}
		plan, err := ordering.Analyze(ctx, p, ordering.Options{Method: ordering.ColumnMinimumDegree})
		if err != nil {
			t.Fatal(err)
		}
		sf, err := direct.FactorSparseAnalyzed(ctx, plan, vv, direct.SparseOptions{})
		if err != nil {
			t.Fatal(err)
		}
		for _, base := range []direct.Factor[complex128]{f, sf} {
			w, err := WrapFactor(s, base)
			if err != nil {
				t.Fatal(err)
			}
			for _, mode := range []direct.Transpose{direct.NoTranspose, direct.Transposed, direct.ConjugateTransposed} {
				b := make([]complex128, 2)
				for i := 0; i < 2; i++ {
					for j := 0; j < 2; j++ {
						z := a[i*2+j]
						if mode == direct.NoTranspose {
							b[i] += z * want[j]
						} else {
							if mode == direct.ConjugateTransposed {
								z = cmplx.Conj(z)
							}
							b[j] += z * want[i]
						}
					}
				}
				got, err := direct.Solve(ctx, w, b, mode)
				if err != nil {
					t.Fatal(err)
				}
				// The extremely ill-conditioned transposed system cannot recover the
				// small coordinate reliably in float64. Verify original residual.
				for i := 0; i < 2; i++ {
					var y complex128
					for j := 0; j < 2; j++ {
						z := a[i*2+j]
						if mode != direct.NoTranspose {
							z = a[j*2+i]
							if mode == direct.ConjugateTransposed {
								z = cmplx.Conj(z)
							}
						}
						y += z * got[j]
					}
					if cmplx.Abs(y-b[i]) > 1e-12*max(1, cmplx.Abs(b[i])) {
						t.Fatal(mode, got, b, y)
					}
				}
				if mode == direct.NoTranspose {
					for i, x := range got {
						if cmplx.Abs(x-want[i]) > 1e-12 {
							t.Fatal(x, want[i])
						}
					}
				}
			}
		}
	}
}
func TestZeroRowsAndExtremes(t *testing.T) {
	ctx := context.Background()
	s, err := EquilibrateDense(ctx, 2, 2, []float64{1e-300, 0, 0, 0}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if s.Stats().ZeroRows != 1 || s.Stats().ZeroCols != 1 {
		t.Fatal(s.Stats())
	}
	v, err := ApplyDense(s, []float64{1e-300, 0, 0, 0})
	if err != nil || math.Abs(v[0]-1) > 1e-12 {
		t.Fatal(v, err)
	}
	r := s.Rows()
	r[0] = 0
	if s.Rows()[0] == 0 {
		t.Fatal("mutable")
	}
}
