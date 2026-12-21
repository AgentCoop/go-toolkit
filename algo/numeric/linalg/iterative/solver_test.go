package iterative_test

import (
	"context"
	"errors"
	"go-toolkit/algo/numeric/linalg/iterative"
	"go-toolkit/algo/numeric/linalg/operator"
	"go-toolkit/algo/numeric/linalg/preconditioner"
	"go-toolkit/ds/matrix/sparse/csr"
	"math"
	"math/cmplx"
	"math/rand"
	"slices"
	"testing"
)

func system[T operator.Scalar](t testing.TB, n int, a []T) (*operator.Sparse[T], *csr.Matrix[T]) {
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
	op, err := operator.NewCSR(m)
	if err != nil {
		t.Fatal(err)
	}
	return op, m
}
func assertSolution(t testing.TB, a operator.Operator[complex128], b, want []complex128, r iterative.Result[complex128], err error) {
	t.Helper()
	if err != nil || !r.Converged || r.Reason != iterative.StopConverged {
		t.Fatalf("%+v %v", r, err)
	}
	for i, x := range r.X {
		if cmplx.Abs(x-want[i]) > 1e-8 || math.IsNaN(cmplx.Abs(x)) {
			t.Fatal(r.X, want)
		}
	}
	actual := make([]complex128, len(b))
	if err := a.Apply(context.Background(), actual, r.X); err != nil {
		t.Fatal(err)
	}
	var res, bnorm float64
	for i, v := range actual {
		res = math.Hypot(res, cmplx.Abs(v-b[i]))
		bnorm = math.Hypot(bnorm, cmplx.Abs(b[i]))
	}
	if res > 1.1e-10*bnorm || math.Abs(res-r.ResidualNorm) > 1e-10*max(1, bnorm) {
		t.Fatal(res, r.ResidualNorm)
	}
}
func TestComplexHPD(t *testing.T) {
	ctx := context.Background()
	a, m := system(t, 4, []complex128{5, 1 + 1i, -.5i, 0, 1 - 1i, 6, 2i, 1, .5i, -2i, 7, 1, 0, 1, 1, 4})
	want := []complex128{1 + 2i, -1 + 1i, 3, -2i}
	b := make([]complex128, 4)
	if err := a.Apply(ctx, b, want); err != nil {
		t.Fatal(err)
	}
	jac, err := preconditioner.Jacobi(ctx, m, preconditioner.Options{})
	if err != nil {
		t.Fatal(err)
	}
	ic, err := preconditioner.IC0(ctx, m, preconditioner.Options{})
	if err != nil {
		t.Fatal(err)
	}
	block, err := preconditioner.BlockJacobi(ctx, m, 3, preconditioner.Options{})
	if err != nil {
		t.Fatal(err)
	}
	ssor, err := preconditioner.SSOR(ctx, m, 1.1, preconditioner.Options{})
	if err != nil {
		t.Fatal(err)
	}
	ilu, err := preconditioner.ILU0(ctx, m, preconditioner.Options{})
	if err != nil {
		t.Fatal(err)
	}
	original := slices.Clone(b)
	for _, method := range []iterative.Method{iterative.MethodCG, iterative.MethodGMRES, iterative.MethodBiCGSTAB, iterative.MethodMINRES} {
		pre := []operator.Operator[complex128]{nil, jac, ic, block, ssor}
		if method == iterative.MethodGMRES || method == iterative.MethodBiCGSTAB {
			pre = append(pre, ilu)
		}
		for _, p := range pre {
			r, err := iterative.Solve(ctx, a, b, iterative.Options[complex128]{Method: method, Preconditioner: p, RelativeTolerance: 1e-10, Restart: 2, MaxIterations: 200})
			t.Log(method, r.Iterations, r.Restarts)
			assertSolution(t, a, b, want, r, err)
		}
	}
	if !slices.Equal(b, original) {
		t.Fatal("modified RHS")
	}
}
func TestNonsymmetricComplex(t *testing.T) {
	ctx := context.Background()
	a, m := system(t, 4, []complex128{4 + 1i, 1, -1i, 0, 0, 5, 3 + 1i, 1, 1, 0, 6 - 1i, 1, 2i, 1, 0, 5})
	want := []complex128{1 + 2i, 2 - 1i, -1, 3}
	b := make([]complex128, 4)
	a.Apply(ctx, b, want)
	ilu, err := preconditioner.ILU0(ctx, m, preconditioner.Options{})
	if err != nil {
		t.Fatal(err)
	}
	for _, method := range []iterative.Method{iterative.MethodGMRES, iterative.MethodBiCGSTAB} {
		for _, p := range []operator.Operator[complex128]{nil, ilu} {
			r, err := iterative.Solve(ctx, a, b, iterative.Options[complex128]{Method: method, Preconditioner: p, RelativeTolerance: 1e-10, Restart: 2})
			assertSolution(t, a, b, want, r, err)
		}
	}
}
func TestMINRESIndefinite(t *testing.T) {
	ctx := context.Background()
	a, err := operator.NewDense(3, []complex128{2, 1i, 0, -1i, -3, 1, 0, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	want := []complex128{1 + 2i, -1, 2i}
	b := make([]complex128, 3)
	a.Apply(ctx, b, want)
	// Positive diagonal preconditioner independent of the indefinite matrix.
	pre, err := preconditioner.JacobiDiagonal(ctx, []complex128{2, 3, 1}, preconditioner.Options{})
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range []operator.Operator[complex128]{nil, pre} {
		r, err := iterative.MINRES(ctx, a, b, iterative.Options[complex128]{Preconditioner: p, RelativeTolerance: 1e-10})
		assertSolution(t, a, b, want, r, err)
	}
	neg, _ := operator.NewDense(1, []float64{-2})
	if _, err := iterative.CG(ctx, neg, []float64{1}, iterative.Options[float64]{}); !errors.Is(err, iterative.ErrNotPositiveDefinite) {
		t.Fatal(err)
	}
}
func TestRandomHermitianIndefinite(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewSource(42))
	for n := 2; n < 15; n++ {
		a := make([]complex128, n*n)
		w := make([]complex128, n)
		for i := 0; i < n; i++ {
			w[i] = complex(rng.Float64(), rng.Float64())
			a[i*n+i] = complex(float64(n+i), 0)
			if i%2 == 0 {
				a[i*n+i] = -a[i*n+i]
			}
			for j := 0; j < i; j++ {
				v := complex(rng.Float64()-.5, rng.Float64()-.5)
				a[i*n+j], a[j*n+i] = v, cmplx.Conj(v)
			}
		}
		op, err := operator.NewDense(n, a)
		if err != nil {
			t.Fatal(err)
		}
		b := make([]complex128, n)
		op.Apply(ctx, b, w)
		p, err := preconditioner.JacobiDiagonal(ctx, func() []complex128 {
			d := make([]complex128, n)
			for i := range d {
				d[i] = complex(cmplx.Abs(a[i*n+i]), 0)
			}
			return d
		}(), preconditioner.Options{})
		if err != nil {
			t.Fatal(err)
		}
		r, err := iterative.MINRES(ctx, op, b, iterative.Options[complex128]{Preconditioner: p, RelativeTolerance: 1e-10})
		assertSolution(t, op, b, w, r, err)
	}
}
func TestMatrixFreeAndInitial(t *testing.T) {
	ctx := context.Background()
	const n = 100
	op, err := operator.NewFunc(n, func(_ context.Context, out, x []float64) error {
		for i, v := range x {
			out[i] = 2 * v
			if i > 0 {
				out[i] -= x[i-1]
			}
			if i+1 < n {
				out[i] -= x[i+1]
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float64, n)
	for i := range want {
		want[i] = math.Sin(float64(i))
	}
	b := make([]float64, n)
	op.Apply(ctx, b, want)
	for _, method := range []iterative.Method{iterative.MethodCG, iterative.MethodGMRES, iterative.MethodBiCGSTAB, iterative.MethodMINRES} {
		r, err := iterative.Solve(ctx, op, b, iterative.Options[float64]{Method: method, Initial: want})
		if err != nil || !r.Converged || r.Iterations != 0 || !slices.Equal(want, r.X) {
			t.Fatal(r, err)
		}
	}
	r, err := iterative.CG(ctx, op, b, iterative.Options[float64]{RelativeTolerance: 1e-10, MaxIterations: 200})
	if err != nil || !r.Converged {
		t.Fatal(r, err)
	}
	for i, v := range r.X {
		if math.Abs(v-want[i]) > 1e-7 {
			t.Fatal(i, v, want[i])
		}
	}
}
func TestFailureModes(t *testing.T) {
	ctx := context.Background()
	a, _ := operator.NewDense(2, []float64{2, 1, 1, 2})
	r, err := iterative.CG(ctx, a, []float64{1, 0}, iterative.Options[float64]{MaxIterations: 1, RelativeTolerance: 1e-14})
	if !errors.Is(err, iterative.ErrNoConvergence) || r.Converged || r.Reason != iterative.StopIterationLimit {
		t.Fatal(r, err)
	}
	z, _ := operator.NewDense(2, []float64{0, 0, 0, 0})
	r, err = iterative.GMRES(ctx, z, []float64{1, 1}, iterative.Options[float64]{})
	if !errors.Is(err, iterative.ErrBreakdown) || r.Converged {
		t.Fatal(r, err)
	}
	r, err = iterative.CG(ctx, a, []float64{0, 0}, iterative.Options[float64]{})
	if err != nil || !r.Converged || r.Iterations != 0 {
		t.Fatal(r, err)
	}
	if _, err := iterative.GMRES(ctx, a, []float64{1, 1}, iterative.Options[float64]{MaxBasisElements: 3}); !errors.Is(err, iterative.ErrBasisLimit) {
		t.Fatal(err)
	}
	if _, err := iterative.PCG(ctx, a, []float64{1, 1}, iterative.Options[float64]{}); !errors.Is(err, iterative.ErrInvalidOptions) {
		t.Fatal(err)
	}
	cancelCtx, cancel := context.WithCancel(ctx)
	op, _ := operator.NewFunc(2, func(_ context.Context, out, x []float64) error { copy(out, x); cancel(); return nil })
	if _, err := iterative.CG(cancelCtx, op, []float64{1, 1}, iterative.Options[float64]{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	bad, _ := operator.NewFunc(2, func(_ context.Context, out, x []float64) error { out[0] = math.NaN(); return nil })
	if _, err := iterative.CG(ctx, bad, []float64{1, 1}, iterative.Options[float64]{}); !errors.Is(err, iterative.ErrNonFinite) {
		t.Fatal(err)
	}
}
