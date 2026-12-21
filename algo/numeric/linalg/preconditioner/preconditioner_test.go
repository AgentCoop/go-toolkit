package preconditioner

import (
	"context"
	"errors"
	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/linalg/operator"
	"go-toolkit/ds/matrix/sparse/csr"
	"math"
	"math/cmplx"
	"slices"
	"sync"
	"testing"
)

func matrix[T Scalar](t testing.TB, n int, a []T) *csr.Matrix[T] {
	t.Helper()
	rp := make([]int, n+1)
	var ci []int
	var v []T
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if a[i*n+j] != 0 || i == j {
				ci = append(ci, j)
				v = append(v, a[i*n+j])
			}
		}
		rp[i+1] = len(v)
	}
	m, err := csr.New(n, n, rp, ci, v)
	if err != nil {
		t.Fatal(err)
	}
	return m
}
func near(t testing.TB, a, b []complex128) {
	t.Helper()
	for i, x := range a {
		if cmplx.Abs(x-b[i]) > 1e-10 || math.IsNaN(cmplx.Abs(x)) {
			t.Fatal(a, b)
		}
	}
}
func TestExactIncompleteTridiagonal(t *testing.T) {
	ctx := context.Background()
	a := []complex128{4, 1 + 1i, 0, 1 - 1i, 5, -2i, 0, 2i, 6}
	m := matrix(t, 3, a)
	op, err := operator.NewCSR(m)
	if err != nil {
		t.Fatal(err)
	}
	want := []complex128{1 + 1i, 2 - 3i, -1 + 1i}
	b := make([]complex128, 3)
	if err := op.Apply(ctx, b, want); err != nil {
		t.Fatal(err)
	}
	ilu, err := ILU0(ctx, m, Options{})
	if err != nil {
		t.Fatal(err)
	}
	ic, err := IC0(ctx, m, Options{})
	if err != nil {
		t.Fatal(err)
	}
	block, err := BlockJacobi(ctx, m, 3, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if ilu.NNZ() != m.NNZ() || ic.NNZ() != 5 {
		t.Fatal(ilu.NNZ(), ic.NNZ())
	}
	for _, f := range []operator.Operator[complex128]{ilu, ic, block} {
		var wg sync.WaitGroup
		for i := 0; i < 8; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				out := make([]complex128, 3)
				if err := f.Apply(ctx, out, b); err != nil {
					t.Error(err)
					return
				}
				for i, x := range out {
					if cmplx.Abs(x-want[i]) > 1e-10 {
						t.Error(out, want)
					}
				}
			}()
		}
		wg.Wait()
	}
}
func TestJacobiBlockAndSSOR(t *testing.T) {
	ctx := context.Background()
	a := []complex128{4, 1 + 1i, 0, 1 - 1i, 5, 2i, 0, -2i, 6}
	m := matrix(t, 3, a)
	b := []complex128{1, 2, 3}
	copyB := slices.Clone(b)
	jac, err := Jacobi(ctx, m, Options{})
	if err != nil {
		t.Fatal(err)
	}
	out := make([]complex128, 3)
	if err := jac.Apply(ctx, out, b); err != nil {
		t.Fatal(err)
	}
	near(t, out, []complex128{.25, .4, .5})
	block, err := BlockJacobi(ctx, m, 2, Options{})
	if err != nil {
		t.Fatal(err)
	}
	f, err := direct.FactorDense(ctx, 3, []complex128{4, 1 + 1i, 0, 1 - 1i, 5, 0, 0, 0, 6})
	if err != nil {
		t.Fatal(err)
	}
	want, _ := f.Solve(ctx, b)
	if err := block.Apply(ctx, out, b); err != nil {
		t.Fatal(err)
	}
	near(t, out, want)
	for _, omega := range []float64{.7, 1, 1.4} {
		ssor, err := SSOR(ctx, m, omega, Options{})
		if err != nil {
			t.Fatal(err)
		}
		// Form the explicit reference M=(D+wL)D^-1(D+wU)/(w(2-w)).
		var q = [9]complex128{}
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				for k := 0; k < 3; k++ {
					if k > i || k > j {
						continue
					}
					l, u := a[3*i+k], a[3*k+j]
					if k != i {
						l *= complex(omega, 0)
					}
					if k != j {
						u *= complex(omega, 0)
					}
					q[i*3+j] += l * u / a[k*3+k] / complex(omega*(2-omega), 0)
				}
			}
		}
		f, err := direct.FactorDense(ctx, 3, q[:])
		if err != nil {
			t.Fatal(err)
		}
		want, err := f.Solve(ctx, b)
		if err != nil {
			t.Fatal(err)
		}
		if err := ssor.Apply(ctx, out, b); err != nil {
			t.Fatal(err)
		}
		near(t, out, want)
	}
	if !slices.Equal(b, copyB) {
		t.Fatal("modified RHS")
	}
}
func TestFailureAndShift(t *testing.T) {
	ctx := context.Background()
	zero := matrix(t, 2, []float64{0, 1, 1, 2})
	if _, err := Jacobi(ctx, zero, Options{}); !errors.Is(err, ErrZeroPivot) {
		t.Fatal(err)
	}
	if _, err := ILU0(ctx, zero, Options{}); !errors.Is(err, ErrZeroPivot) {
		t.Fatal(err)
	}
	if _, err := IC0(ctx, zero, Options{}); !errors.Is(err, ErrNotPositiveDefinite) {
		t.Fatal(err)
	}
	if _, err := ILU0(ctx, zero, Options{DiagonalShift: 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := IC0(ctx, zero, Options{DiagonalShift: 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := SSOR(ctx, zero, 2, Options{}); !errors.Is(err, ErrInvalidOptions) {
		t.Fatal(err)
	}
	if _, err := BlockJacobi(ctx, zero, 2, Options{MaxBlockElements: 3}); !errors.Is(err, ErrStorageLimit) {
		t.Fatal(err)
	}
	if _, err := JacobiDiagonal(ctx, []float64{math.NaN()}, Options{}); !errors.Is(err, ErrNonFinite) {
		t.Fatal(err)
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := ILU0(c, zero, Options{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
