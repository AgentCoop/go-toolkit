package cuda

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"os"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/lapack"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
)

func lapIdentity(n int) refMatrix {
	a := refMatrix{n, n, make([]complex128, n*n)}
	for i := 0; i < n; i++ {
		a.v[i*n+i] = 1
	}
	return a
}
func lapZero(m, n int) refMatrix { return refMatrix{m, n, make([]complex128, m*n)} }
func TestLAPACKBackends(t *testing.T) {
	ctx := context.Background()
	run := func(t *testing.T, e *compute.Execution, gpu bool) {
		t.Run("FP32", func(t *testing.T) { exerciseLAPACK(t, e, gpu, lapack.Float32()) })
		t.Run("FP64", func(t *testing.T) { exerciseLAPACK(t, e, gpu, lapack.Float64()) })
		t.Run("C64", func(t *testing.T) { exerciseLAPACK(t, e, gpu, lapack.Complex64()) })
		t.Run("C128", func(t *testing.T) { exerciseLAPACK(t, e, gpu, lapack.Complex128()) })
	}
	t.Run("CPU", func(t *testing.T) {
		rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
		check(t, err)
		t.Cleanup(func() { check(t, rt.Close()) })
		ds, err := rt.Devices(ctx)
		check(t, err)
		d, err := rt.Open(ctx, ds[0].ID)
		check(t, err)
		e, err := rt.Execution(d)
		check(t, err)
		run(t, e, false)
	})
	t.Run("CUDA", func(t *testing.T) {
		_, e, info := setupNativeCUDA(t)
		if !info.HasFeature(numericalPTX) {
			if os.Getenv("CUDA_REQUIRE_NUMERICAL_PTX") == "1" {
				t.Fatal("numerical PTX required")
			}
			t.Skip("numerical PTX unavailable")
		}
		run(t, e, true)
	})
}
func exerciseLAPACK[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o lapack.Operations[T]) {
	t.Run("LU", func(t *testing.T) { exerciseLU(t, e, gpu, o) })
	t.Run("Cholesky", func(t *testing.T) { exerciseCholesky(t, e, gpu, o) })
	t.Run("QR_LQ", func(t *testing.T) { exerciseHouseholder(t, e, gpu, o) })
	t.Run("GELS", func(t *testing.T) { exerciseGELS(t, e, gpu, o) })
	t.Run("Spectral", func(t *testing.T) { exerciseSpectral(t, e, gpu, o) })
	t.Run("RankRevealing", func(t *testing.T) { exerciseRankRevealing(t, e, gpu, o) })
}
func exerciseLU[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o lapack.Operations[T]) {
	ctx := context.Background()
	s, err := e.NewStream(ctx)
	check(t, err)
	defer func() {
		if err := s.Close(); err != nil && !errors.Is(err, lapack.ErrSingular) {
			t.Error(err)
		}
	}()
	// Row exchange is necessary at both first and second pivots.
	a0 := refCast[T](refMatrix{3, 3, []complex128{0, 2 + 1i, 1, 1 - 1i, 0, 3, 5, 2, 1 + 2i}})
	a, ar := l3Matrix[T](t, e, gpu, a0)
	piv, pr := blasTestVector(t, e, gpu, make([]int64, 3))
	x0 := refCast[T](refMatrix{3, 2, []complex128{1 + 1i, 3, 2, 4 - 1i, -1, 2 + 2i}})
	b, br := l3Matrix[T](t, e, gpu, refMul(a0, x0))
	check(t, o.GESVAsync(ctx, s, a, b, piv))
	check(t, s.Synchronize(ctx))
	l3Compare[T](t, "GESV", br(), x0)
	// Verify compact rectangular LU for tall and wide matrices separately.
	for _, shape := range [][2]int{{4, 3}, {3, 5}} {
		m, n := shape[0], shape[1]
		in := refCast[T](refData(m, n, 4))
		for i := 0; i < min(m, n); i++ {
			in.v[i*n+i] += 5
		}
		mat, read := l3Matrix[T](t, e, gpu, in)
		ip, readPiv := blasTestVector(t, e, gpu, make([]int64, min(m, n)))
		check(t, o.GETRF(ctx, e, mat, ip))
		fac := read()
		k := min(m, n)
		l, u := lapZero(m, k), lapZero(k, n)
		for i := 0; i < m; i++ {
			for j := 0; j < k; j++ {
				if i == j {
					l.v[i*k+j] = 1
				} else if i > j {
					l.v[i*k+j] = fac.at(i, j)
				}
			}
		}
		for i := 0; i < k; i++ {
			for j := i; j < n; j++ {
				u.v[i*n+j] = fac.at(i, j)
			}
		}
		pa := refMatrix{m, n, append([]complex128(nil), in.v...)}
		for i, p := range readPiv() {
			for j := 0; j < n; j++ {
				pi := int(p)*n + j
				pa.v[i*n+j], pa.v[pi] = pa.v[pi], pa.v[i*n+j]
			}
		}
		l3Compare[T](t, "PA=LU", refMul(l, u), pa)
	}
	for _, trans := range []linalg.Transpose{linalg.NoTrans, linalg.Trans, linalg.ConjTrans} {
		rhs, read := l3Matrix[T](t, e, gpu, refMul(refTranspose(a0, trans), x0))
		check(t, o.GETRS(ctx, e, a, rhs, piv, trans))
		l3Compare[T](t, "GETRS", read(), x0)
	}
	inv, readInv := l3Matrix[T](t, e, gpu, lapZero(3, 3))
	before := ar()
	check(t, o.GETRIAsync(ctx, s, a, inv, piv))
	check(t, s.Synchronize(ctx))
	l3Compare[T](t, "inverse", refMul(a0, readInv()), lapIdentity(3))
	l3Compare[T](t, "factor retained", ar(), before)
	if pr()[0] != 2 {
		t.Fatalf("expected pivot 2, got %v", pr())
	}
	invalid, _ := blasTestVector(t, e, gpu, []int64{0, 0, 2})
	rhs, readRHS := l3Matrix[T](t, e, gpu, x0)
	if err := o.GETRS(ctx, e, a, rhs, invalid, linalg.NoTrans); !errors.Is(err, lapack.ErrInvalidPivot) {
		t.Fatalf("invalid pivot: %v", err)
	}
	l3Compare[T](t, "RHS retained", readRHS(), x0)
	singular, _ := l3Matrix[T](t, e, gpu, refMatrix{3, 3, []complex128{1, 2, 3, 1, 2, 3, 0, 0, 0}})
	if err := o.GESV(ctx, e, singular, rhs, piv); !errors.Is(err, lapack.ErrSingular) {
		t.Fatalf("singular: %v", err)
	}
	l3Compare[T](t, "singular RHS", readRHS(), x0)
	if err := o.GETRS(ctx, e, a, a, piv, linalg.NoTrans); !errors.Is(err, vector.ErrAliasing) {
		t.Fatalf("alias: %v", err)
	}
	// Error publication for checked async factorization.
	bad, _ := l3Matrix[T](t, e, gpu, lapZero(3, 3))
	asyncErr := o.GESVAsync(ctx, s, bad, rhs, piv)
	if asyncErr == nil {
		asyncErr = s.Synchronize(ctx)
	}
	if !errors.Is(asyncErr, lapack.ErrSingular) {
		t.Fatalf("async singular: %v", asyncErr)
	}
	l3Compare[T](t, "async singular RHS", readRHS(), x0)
}
func exerciseCholesky[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o lapack.Operations[T]) {
	ctx := context.Background()
	s, err := e.NewStream(ctx)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	l := refCast[T](refMatrix{3, 3, []complex128{3, 0, 0, 1 + 1i, 4, 0, 2 - 1i, -1 + 2i, 2}})
	a0 := refMul(l, refTranspose(l, linalg.ConjTrans))
	x0 := refCast[T](refData(3, 2, 2))
	for _, tri := range []linalg.Triangle{linalg.Lower, linalg.Upper} {
		stored := refMatrix{3, 3, append([]complex128(nil), a0.v...)}
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				if !selected(tri, i, j) {
					stored.v[i*3+j] = complex(math.NaN(), 0)
				}
			}
		}
		if viewComplex[T]() {
			for i := 0; i < 3; i++ {
				stored.v[i*3+i] = complex(real(stored.v[i*3+i]), math.NaN())
			}
		}
		a, read := l3Matrix[T](t, e, gpu, stored)
		b, br := l3Matrix[T](t, e, gpu, refMul(a0, x0))
		check(t, o.POSV(ctx, e, a, b, tri))
		l3Compare[T](t, "POSV", br(), x0)
		expected := l
		if tri == linalg.Upper {
			expected = refTranspose(l, linalg.ConjTrans)
		}
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				if !selected(tri, i, j) {
					expected.v = append([]complex128(nil), expected.v...)
					expected.v[3*i+j] = stored.at(i, j)
				}
			}
		}
		l3Compare[T](t, "POTRF", read(), expected)
		inv, ir := l3Matrix[T](t, e, gpu, lapZero(3, 3))
		check(t, o.POTRIAsync(ctx, s, a, inv, tri))
		check(t, s.Synchronize(ctx))
		l3Compare[T](t, "POTRI", refMul(a0, ir()), lapIdentity(3))
		bb, bbr := l3Matrix[T](t, e, gpu, refMul(a0, x0))
		check(t, o.POTRSAsync(ctx, s, a, bb, tri))
		check(t, s.Synchronize(ctx))
		l3Compare[T](t, "POTRS", bbr(), x0)
		// TRTRI ignores the opposite triangle and optionally its diagonal.
		for _, trans := range []linalg.Transpose{linalg.NoTrans, linalg.Trans, linalg.ConjTrans} {
			inv, ir := l3Matrix[T](t, e, gpu, lapZero(3, 3))
			check(t, o.TRTRI(ctx, e, a, inv, linalg.TriangularOptions{Triangle: tri, Trans: trans}))
			tt := refMatrix{3, 3, append([]complex128(nil), expected.v...)}
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ {
					if !selected(tri, i, j) {
						tt.v[3*i+j] = 0
					}
				}
			}
			l3Compare[T](t, "TRTRI", refMul(refTranspose(tt, trans), ir()), lapIdentity(3))
		}
	}
	bad, _ := l3Matrix[T](t, e, gpu, refMatrix{2, 2, []complex128{1, 2, 2, 1}})
	if err := o.POTRF(ctx, e, bad, linalg.Lower); !errors.Is(err, lapack.ErrNotPositiveDefinite) {
		t.Fatalf("indefinite: %v", err)
	}
}
func viewComplex[T vector.Number]() bool {
	switch any(*new(T)).(type) {
	case complex64, complex128:
		return true
	}
	return false
}
func exerciseHouseholder[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o lapack.Operations[T]) {
	ctx := context.Background()
	s, err := e.NewStream(ctx)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	for _, lq := range []bool{false, true} {
		for _, dim := range [][2]int{{4, 3}, {3, 4}, {3, 3}} {
			t.Run(fmt.Sprintf("lq=%t_%dx%d", lq, dim[0], dim[1]), func(t *testing.T) {
				m, n := dim[0], dim[1]
				in := refCast[T](refData(m, n, 7))
				k := min(m, n)
				a, ar := l3Matrix[T](t, e, gpu, in)
				tau, _ := blasTestVector(t, e, gpu, make([]T, k))
				d := m
				if lq {
					d = n
				}
				q, qr := l3Matrix[T](t, e, gpu, lapZero(d, d))
				if lq {
					check(t, o.GELQFAsync(ctx, s, a, tau))
					check(t, o.ORGLQAsync(ctx, s, a, q, tau))
				} else {
					check(t, o.GEQRFAsync(ctx, s, a, tau))
					check(t, o.ORGQRAsync(ctx, s, a, q, tau))
				}
				check(t, s.Synchronize(ctx))
				q0 := qr()
				l3Compare[T](t, "Q orthogonality", refMul(refTranspose(q0, linalg.ConjTrans), q0), lapIdentity(d))
				f := ar()
				for i := 0; i < m; i++ {
					for j := 0; j < n; j++ {
						if !lq && i > j || lq && i < j {
							f.v[i*n+j] = 0
						}
					}
				}
				reconstructed := refMatrix{}
				if lq {
					reconstructed = refMul(f, q0)
				} else {
					reconstructed = refMul(q0, f)
				}
				l3Compare[T](t, "reconstruct", reconstructed, in)
				for _, side := range []linalg.Side{linalg.Left, linalg.Right} {
					for _, trans := range []linalg.Transpose{linalg.NoTrans, linalg.Trans, linalg.ConjTrans} {
						var b0 refMatrix
						if side == linalg.Left {
							b0 = refCast[T](refData(d, 2, 1))
						} else {
							b0 = refCast[T](refData(2, d, 1))
						}
						b, br := l3Matrix[T](t, e, gpu, b0)
						opts := lapack.QOptions{Side: side, Trans: trans}
						if lq {
							check(t, o.ORMLQ(ctx, e, a, b, tau, opts))
						} else {
							check(t, o.ORMQR(ctx, e, a, b, tau, opts))
						}
						oq := refTranspose(q0, trans)
						var want refMatrix
						if side == linalg.Left {
							want = refMul(oq, b0)
						} else {
							want = refMul(b0, oq)
						}
						l3Compare[T](t, "apply Q", br(), want)
					}
				}
			})
		}
	}
}
func exerciseGELS[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o lapack.Operations[T]) {
	ctx := context.Background()
	for _, dim := range [][2]int{{4, 2}, {2, 4}, {3, 3}} {
		m, n := dim[0], dim[1]
		a0 := refCast[T](refData(m, n, 1))
		for i := 0; i < min(m, n); i++ {
			a0.v[i*n+i] += 4
		}
		var x0 refMatrix
		if m < n {
			// A^H*y belongs to the row space, hence is the minimum-norm
			// solution for its generated RHS.
			x0 = refMul(refTranspose(a0, linalg.ConjTrans), refCast[T](refData(m, 2, 3)))
		} else {
			x0 = refCast[T](refData(n, 2, 4))
		}
		rhs := refMul(a0, x0)
		b0 := lapZero(max(m, n), 2)
		copy(b0.v, rhs.v)
		a, _ := l3Matrix[T](t, e, gpu, a0)
		b, br := l3Matrix[T](t, e, gpu, b0)
		tau, _ := blasTestVector(t, e, gpu, make([]T, min(m, n)))
		check(t, o.GELS(ctx, e, a, b, tau))
		got := br()
		got.r = n
		got.v = got.v[:n*2]
		l3Compare[T](t, "GELS", got, x0)
		// Residual check independently of the solution comparison.
		l3Compare[T](t, "residual", refMul(a0, got), rhs)
	}
	// A genuinely inconsistent least-squares problem: residual is
	// orthogonal to the column space, rather than identically zero.
	a0 := refCast[T](refMatrix{3, 2, []complex128{1, 0, 0, 1, 1 + 1i, 2}})
	b0 := refCast[T](refMatrix{3, 1, []complex128{1, 3, 4 - 1i}})
	a, _ := l3Matrix[T](t, e, gpu, a0)
	b, br := l3Matrix[T](t, e, gpu, b0)
	tau, _ := blasTestVector(t, e, gpu, make([]T, 2))
	check(t, o.GELS(ctx, e, a, b, tau))
	x := br()
	x.r = 2
	x.v = x.v[:2]
	res := refAdd(refMul(a0, x), refScale(b0, -1))
	normal := refMul(refTranspose(a0, linalg.ConjTrans), res)
	for _, v := range normal.v {
		if cmplx.Abs(v) > 1e-4 {
			t.Fatalf("nonorthogonal residual: %v", normal.v)
		}
	}
}

func exerciseSpectral[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o lapack.Operations[T]) {
	ctx := context.Background()
	stream, err := e.NewStream(ctx)
	check(t, err)
	defer func() { check(t, stream.Close()) }()
	// Hermitian matrix with positive and negative eigenvalues. Poison the
	// unselected triangle and imaginary diagonals to verify storage semantics.
	a0 := refCast[T](refMatrix{3, 3, []complex128{2, 2 + 1i, -1i, 2 - 1i, -3, 1 + 2i, 1i, 1 - 2i, 1}})
	for _, tri := range []linalg.Triangle{linalg.Lower, linalg.Upper} {
		stored := refMatrix{3, 3, append([]complex128(nil), a0.v...)}
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				if !selected(tri, i, j) {
					stored.v[i*3+j] = complex(math.NaN(), 0)
				}
			}
		}
		if viewComplex[T]() {
			for i := 0; i < 3; i++ {
				stored.v[i*3+i] = complex(real(stored.v[i*3+i]), math.NaN())
			}
		}
		a, _ := l3Matrix[T](t, e, gpu, stored)
		z, zr := l3Matrix[T](t, e, gpu, lapZero(3, 3))
		w, wr := blasTestVector(t, e, gpu, make([]float64, 3))
		check(t, o.HEEVAsync(ctx, stream, a, z, w, tri, lapack.JacobiOptions{}))
		check(t, stream.Synchronize(ctx))
		values := wr()
		if values[0] > values[1] || values[1] > values[2] {
			t.Fatalf("eigenvalues not sorted: %v", values)
		}
		q := zr()
		d := lapZero(3, 3)
		for i, v := range values {
			d.v[i*3+i] = complex(v, 0)
		}
		l3Compare[T](t, "eigenvectors", refMul(refTranspose(q, linalg.ConjTrans), q), lapIdentity(3))
		l3Compare[T](t, "eigen residual", refMul(a0, q), refMul(q, d))
		l3Compare[T](t, "eigen reconstruction", refMul(refMul(q, d), refTranspose(q, linalg.ConjTrans)), a0)
	}
	for _, dim := range [][2]int{{5, 3}, {3, 5}, {3, 3}, {1, 4}, {4, 1}, {4, 4}} {
		m, n := dim[0], dim[1]
		k := min(m, n)
		t.Run(fmt.Sprintf("SVD-%dx%d", m, n), func(t *testing.T) {
			a0 := refCast[T](refData(m, n, 7))
			if m == 4 && n == 4 { // exact zeros and repeated singular values
				a0 = refMatrix{4, 4, []complex128{2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}
			}
			a, _ := l3Matrix[T](t, e, gpu, a0)
			u, ur := l3Matrix[T](t, e, gpu, lapZero(m, k))
			vh, vr := l3Matrix[T](t, e, gpu, lapZero(k, n))
			sigma, sr := blasTestVector(t, e, gpu, make([]float64, k))
			check(t, o.GESVDAsync(ctx, stream, a, u, vh, sigma, lapack.JacobiOptions{}))
			check(t, stream.Synchronize(ctx))
			values := sr()
			for i, x := range values {
				if x < 0 || i > 0 && x > values[i-1] {
					t.Fatalf("singular values %v", values)
				}
			}
			d := lapZero(k, k)
			for i, x := range values {
				d.v[i*k+i] = complex(x, 0)
			}
			uu, vv := ur(), vr()
			l3Compare[T](t, "U orthogonality", refMul(refTranspose(uu, linalg.ConjTrans), uu), lapIdentity(k))
			l3Compare[T](t, "VH orthogonality", refMul(vv, refTranspose(vv, linalg.ConjTrans)), lapIdentity(k))
			l3Compare[T](t, "SVD reconstruction", refMul(refMul(uu, d), vv), a0)
		})
	}
	// A one-sweep tolerance budget should fail for a nontrivial dense matrix.
	a, _ := l3Matrix[T](t, e, gpu, a0)
	z, _ := l3Matrix[T](t, e, gpu, lapZero(3, 3))
	w, _ := blasTestVector(t, e, gpu, make([]float64, 3))
	if err := o.HEEV(ctx, e, a, z, w, linalg.Lower, lapack.JacobiOptions{MaxSweeps: 1, Tolerance: 1e-14}); !errors.Is(err, lapack.ErrNoConvergence) {
		t.Fatalf("expected convergence error, got %v", err)
	}
}

func exerciseRankRevealing[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o lapack.Operations[T]) {
	ctx := context.Background()
	// Four columns with distinct norms and two rows; the longest column
	// must pivot into the first position, and all columns must be permuted.
	a0 := refCast[T](refMatrix{2, 4, []complex128{1, 2 + 1i, -1, 10, 0, 3, 2 - 1i, 1}})
	a, ar := l3Matrix[T](t, e, gpu, a0)
	tau, _ := blasTestVector(t, e, gpu, make([]T, 2))
	piv, pr := blasTestVector(t, e, gpu, make([]int64, 4))
	q, qr := l3Matrix[T](t, e, gpu, lapZero(2, 2))
	s, err := e.NewStream(ctx)
	check(t, err)
	defer func() { check(t, s.Close()) }()
	check(t, o.GEQP3Async(ctx, s, a, tau, piv))
	check(t, o.ORGQRAsync(ctx, s, a, q, tau))
	check(t, s.Synchronize(ctx))
	perm := pr()
	if perm[0] != 3 {
		t.Fatalf("GEQP3 selected %v", perm)
	}
	ap := lapZero(2, 4)
	seen := map[int64]bool{}
	for j, p := range perm {
		if p < 0 || p >= 4 || seen[p] {
			t.Fatalf("bad permutation %v", perm)
		}
		seen[p] = true
		for i := 0; i < 2; i++ {
			ap.v[i*4+j] = a0.at(i, int(p))
		}
	}
	r := ar()
	r.v[4] = 0
	l3Compare[T](t, "pivoted QR", refMul(qr(), r), ap)
	// Rank-one tall problem: construct a known minimum-norm solution in
	// the row space, including a complex column multiplier.
	a0 = refCast[T](refMatrix{3, 3, []complex128{1, 2 + 1i, 0, 2, 4 + 2i, 0, -1, -2 - 1i, 0}})
	x0 := refMul(refTranspose(a0, linalg.ConjTrans), refCast[T](refData(3, 2, 3)))
	b0 := refMul(a0, x0)
	a, _ = l3Matrix[T](t, e, gpu, a0)
	b, br := l3Matrix[T](t, e, gpu, b0)
	x, xr := l3Matrix[T](t, e, gpu, lapZero(3, 2))
	u, _ := l3Matrix[T](t, e, gpu, lapZero(3, 3))
	vh, _ := l3Matrix[T](t, e, gpu, lapZero(3, 3))
	sigma, _ := blasTestVector(t, e, gpu, make([]float64, 3))
	rank, rr := blasTestVector(t, e, gpu, []int64{-1})
	check(t, o.GELSS(ctx, e, a, b, x, u, vh, sigma, rank, -1, lapack.JacobiOptions{}))
	if rr()[0] != 1 {
		t.Fatalf("rank: got %d", rr()[0])
	}
	l3Compare[T](t, "GELSS minimum norm", xr(), x0)
	l3Compare[T](t, "GELSS RHS retained", br(), b0)
}
