package cuda

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"os"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Reference calculations use flat complex128 matrices and ordinary matrix
// products, independently of the kernels' triangular substitution order.
type refMatrix struct {
	r, c int
	v    []complex128
}

func (a refMatrix) at(i, j int) complex128 { return a.v[i*a.c+j] }
func refData(r, c, seed int) refMatrix {
	a := refMatrix{r, c, make([]complex128, r*c)}
	for i := range a.v {
		a.v[i] = complex(float64((i+seed)%7-3)/2, float64((i*3+seed)%5-2)/3)
	}
	return a
}
func refTranspose(a refMatrix, trans linalg.Transpose) refMatrix {
	if trans == linalg.NoTrans {
		return a
	}
	b := refMatrix{a.c, a.r, make([]complex128, len(a.v))}
	for i := 0; i < b.r; i++ {
		for j := 0; j < b.c; j++ {
			v := a.at(j, i)
			if trans == linalg.ConjTrans {
				v = cmplx.Conj(v)
			}
			b.v[i*b.c+j] = v
		}
	}
	return b
}
func refMul(a, b refMatrix) refMatrix {
	if a.c != b.r {
		panic("reference dimension mismatch")
	}
	c := refMatrix{a.r, b.c, make([]complex128, a.r*b.c)}
	for i := 0; i < c.r; i++ {
		for j := 0; j < c.c; j++ {
			for k := 0; k < a.c; k++ {
				c.v[i*c.c+j] += a.at(i, k) * b.at(k, j)
			}
		}
	}
	return c
}
func refScale(a refMatrix, alpha complex128) refMatrix {
	c := refMatrix{a.r, a.c, make([]complex128, len(a.v))}
	for i, v := range a.v {
		c.v[i] = alpha * v
	}
	return c
}
func refAdd(a, b refMatrix) refMatrix {
	c := refMatrix{a.r, a.c, make([]complex128, len(a.v))}
	for i, v := range a.v {
		c.v[i] = v + b.v[i]
	}
	return c
}
func selected(t linalg.Triangle, i, j int) bool {
	return t == linalg.Lower && i >= j || t == linalg.Upper && i <= j
}
func refStructured(a refMatrix, tri linalg.Triangle, herm, triangular, unit bool) (refMatrix, refMatrix) {
	storage := refMatrix{a.r, a.c, append([]complex128(nil), a.v...)}
	full := refMatrix{a.r, a.c, make([]complex128, len(a.v))}
	poison := complex(math.NaN(), math.NaN())
	for i := 0; i < a.r; i++ {
		for j := 0; j < a.c; j++ {
			z := i*a.c + j
			if !selected(tri, i, j) {
				storage.v[z] = poison
				if !triangular {
					full.v[z] = a.at(j, i)
					if herm {
						full.v[z] = cmplx.Conj(full.v[z])
					}
				}
			} else if i == j && unit {
				storage.v[z] = poison
				full.v[z] = 1
			} else if i == j && herm {
				storage.v[z] = complex(real(a.v[z]), math.NaN())
				full.v[z] = complex(real(a.v[z]), 0)
			} else {
				full.v[z] = a.v[z]
			}
		}
	}
	return storage, full
}
func refSelected(c, value refMatrix, opts linalg.RankOptions, herm bool) refMatrix {
	out := refMatrix{c.r, c.c, append([]complex128(nil), c.v...)}
	for i := 0; i < c.r; i++ {
		for j := 0; j < c.c; j++ {
			if selected(opts.Triangle, i, j) {
				v := value.at(i, j)
				if herm && i == j {
					v = complex(real(v), 0)
				}
				out.v[i*c.c+j] = v
			}
		}
	}
	return out
}
func l3Cast[T vector.Number](v complex128) T {
	var z T
	switch any(z).(type) {
	case float32:
		return any(float32(real(v))).(T)
	case float64:
		return any(real(v)).(T)
	case complex64:
		return any(complex64(v)).(T)
	case complex128:
		return any(v).(T)
	default:
		panic("unsupported dtype")
	}
}
func l3Wide[T vector.Number](v T) complex128 {
	switch x := any(v).(type) {
	case float32:
		return complex(float64(x), 0)
	case float64:
		return complex(x, 0)
	case complex64:
		return complex128(x)
	case complex128:
		return x
	default:
		panic("unsupported dtype")
	}
}
func refCast[T vector.Number](a refMatrix) refMatrix {
	b := refMatrix{a.r, a.c, make([]complex128, len(a.v))}
	for i, v := range a.v {
		b.v[i] = l3Wide(l3Cast[T](v))
	}
	return b
}

// Every matrix uses a padded, reversed row layout. The padding checks catch
// writes outside the logical view, including on the CUDA device.
func l3Matrix[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, a refMatrix) (view.Matrix[T], func() refMatrix) {
	t.Helper()
	ctx := context.Background()
	stride := a.c + 2
	offset := 1
	if a.r > 0 {
		offset += (a.r - 1) * stride
	}
	data := make([]T, a.r*stride+2)
	sentinel := l3Cast[T](12345)
	for i := range data {
		data[i] = sentinel
	}
	mask := make([]bool, len(data))
	for i := 0; i < a.r; i++ {
		for j := 0; j < a.c; j++ {
			z := offset - i*stride + j
			data[z] = l3Cast[T](a.at(i, j))
			mask[z] = true
		}
	}
	var m view.Matrix[T]
	var read func()
	if gpu {
		b, err := e.Allocate(ctx, len(data)*view.DTypeOf[T]().Size())
		check(t, err)
		t.Cleanup(func() { check(t, b.Close()) })
		v, err := view.NewBufferVector[T](b, len(data))
		check(t, err)
		check(t, transfer.Upload(ctx, v, data))
		d, err := descriptor.NewStrided(view.DTypeOf[T](), descriptor.Shape{a.r, a.c}, []int{-stride, 1})
		check(t, err)
		dense, err := view.FromBuffer[T](b, offset, d)
		check(t, err)
		m, err = dense.AsMatrix()
		check(t, err)
		read = func() { check(t, transfer.Download(ctx, data, v)) }
	} else {
		var err error
		m, err = view.NewStridedMatrix(e.Device(), data, offset, a.r, a.c, -stride, 1)
		check(t, err)
		read = func() {}
	}
	return m, func() refMatrix {
		read()
		for i, v := range data {
			if !mask[i] && v != sentinel {
				t.Fatalf("padding modified at %d: %v", i, v)
			}
		}
		out := refMatrix{a.r, a.c, make([]complex128, len(a.v))}
		for i := 0; i < a.r; i++ {
			for j := 0; j < a.c; j++ {
				out.v[i*a.c+j] = l3Wide(data[offset-i*stride+j])
			}
		}
		return out
	}
}
func l3Compare[T vector.Number](t *testing.T, label string, got, want refMatrix) {
	t.Helper()
	tolerance := 1e-10
	if view.DTypeOf[T]() == descriptor.Float32 || view.DTypeOf[T]() == descriptor.Complex64 {
		tolerance = 3e-4
	}
	want = refCast[T](want)
	for i, v := range got.v {
		w := want.v[i]
		if math.IsNaN(real(w)) || math.IsNaN(imag(w)) {
			if math.IsNaN(real(v)) != math.IsNaN(real(w)) || math.IsNaN(imag(v)) != math.IsNaN(imag(w)) {
				t.Fatalf("%s[%d]: got %v want %v", label, i, v, w)
			}
			continue
		}
		if math.IsNaN(cmplx.Abs(v)) || cmplx.Abs(v-w) > tolerance*math.Max(1, cmplx.Abs(w)) {
			t.Fatalf("%s[%d]: got %v want %v", label, i, v, w)
		}
	}
}

func TestLevel3Backends(t *testing.T) {
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	check(t, err)
	defer rt.Close()
	infos, err := rt.Devices(ctx)
	check(t, err)
	dev, err := rt.Open(ctx, infos[0].ID)
	check(t, err)
	e, err := rt.Execution(dev)
	check(t, err)
	run := func(t *testing.T, e *compute.Execution, gpu bool) {
		t.Run("FP32", func(t *testing.T) { exerciseLevel3(t, e, gpu, linalg.Float32()) })
		t.Run("FP64", func(t *testing.T) { exerciseLevel3(t, e, gpu, linalg.Float64()) })
		t.Run("Complex64", func(t *testing.T) { exerciseLevel3(t, e, gpu, linalg.Complex64()) })
		t.Run("Complex128", func(t *testing.T) { exerciseLevel3(t, e, gpu, linalg.Complex128()) })
	}
	t.Run("CPU", func(t *testing.T) { run(t, e, false) })
	t.Run("CUDA", func(t *testing.T) {
		_, e, info := setupNativeCUDA(t)
		if !info.HasFeature(numericalPTX) {
			if os.Getenv("CUDA_REQUIRE_NUMERICAL_PTX") == "1" {
				t.Fatal("Level 3 numerical PTX required")
			}
			t.Skip("Level 3 requires PTX 8.8")
		}
		run(t, e, true)
	})
}
func exerciseLevel3[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o linalg.Operations[T]) {
	ctx := context.Background()
	alpha, beta := l3Cast[T](complex(1.25, -0.5)), l3Cast[T](complex(-0.5, 0.25))
	al, be := l3Wide(alpha), l3Wide(beta)
	transposes := []linalg.Transpose{linalg.NoTrans, linalg.Trans, linalg.ConjTrans}
	// Execute all nine combinations of transpose modes, alternating sync
	// and async calls. Initialized C also verifies beta accumulation.
	for i, ta := range transposes {
		for j, tb := range transposes {
			a := refCast[T](refData(2, 3, 1))
			b := refCast[T](refData(3, 4, 2))
			if ta != linalg.NoTrans {
				a = refTranspose(a, linalg.Trans)
			}
			if tb != linalg.NoTrans {
				b = refTranspose(b, linalg.Trans)
			}
			c := refCast[T](refData(2, 4, 3))
			av, _ := l3Matrix[T](t, e, gpu, a)
			bv, _ := l3Matrix[T](t, e, gpu, b)
			cv, read := l3Matrix[T](t, e, gpu, c)
			opts := linalg.GEMMOptions{TransA: ta, TransB: tb}
			if (i+j)%2 == 0 {
				check(t, o.GEMMEx(ctx, e, cv, av, bv, alpha, beta, opts))
			} else {
				s, err := e.NewStream(ctx)
				check(t, err)
				check(t, o.GEMMExAsync(ctx, s, cv, av, bv, alpha, beta, opts))
				check(t, s.Synchronize(ctx))
				check(t, s.Close())
			}
			want := refAdd(refScale(refMul(refTranspose(a, ta), refTranspose(b, tb)), al), refScale(c, be))
			l3Compare[T](t, "gemm", read(), want)
		}
	}
	for _, side := range []linalg.Side{linalg.Left, linalg.Right} {
		for _, tri := range []linalg.Triangle{linalg.Lower, linalg.Upper} {
			for _, herm := range []bool{false, true} {
				n := 3
				rows, cols := n, 2
				if side == linalg.Right {
					rows, cols = 2, n
				}
				a, full := refStructured(refCast[T](refData(n, n, 5)), tri, herm, false, false)
				b, c := refCast[T](refData(rows, cols, 2)), refCast[T](refData(rows, cols, 4))
				av, _ := l3Matrix[T](t, e, gpu, a)
				bv, _ := l3Matrix[T](t, e, gpu, b)
				cv, read := l3Matrix[T](t, e, gpu, c)
				opts := linalg.SymmetricOptions{Side: side, Triangle: tri}
				if tri == linalg.Upper {
					s, err := e.NewStream(ctx)
					check(t, err)
					if herm {
						check(t, o.HEMMAsync(ctx, s, cv, av, bv, alpha, beta, opts))
					} else {
						check(t, o.SYMMAsync(ctx, s, cv, av, bv, alpha, beta, opts))
					}
					check(t, s.Synchronize(ctx))
					check(t, s.Close())
				} else if herm {
					check(t, o.HEMM(ctx, e, cv, av, bv, alpha, beta, opts))
				} else {
					check(t, o.SYMM(ctx, e, cv, av, bv, alpha, beta, opts))
				}
				var p refMatrix
				if side == linalg.Left {
					p = refMul(full, b)
				} else {
					p = refMul(b, full)
				}
				l3Compare[T](t, "structured", read(), refAdd(refScale(p, al), refScale(c, be)))
			}
		}
	}
	for _, herm := range []bool{false, true} {
		for _, two := range []bool{false, true} {
			trans := linalg.Trans
			if herm {
				trans = linalg.ConjTrans
			}
			for _, tr := range []linalg.Transpose{linalg.NoTrans, trans} {
				for _, tri := range []linalg.Triangle{linalg.Lower, linalg.Upper} {
					a, b := refCast[T](refData(3, 2, 1)), refCast[T](refData(3, 2, 4))
					if !two {
						b = a
					}
					if tr != linalg.NoTrans {
						a = refTranspose(a, linalg.Trans)
						b = refTranspose(b, linalg.Trans)
					}
					original := refCast[T](refData(3, 3, 3))
					c := refMatrix{3, 3, append([]complex128(nil), original.v...)}
					if herm {
						for i := 0; i < 3; i++ {
							original.v[i*3+i] = complex(real(original.v[i*3+i]), 0)
							c.v[i*3+i] = complex(real(c.v[i*3+i]), math.NaN())
						}
					}
					av, _ := l3Matrix[T](t, e, gpu, a)
					bv, _ := l3Matrix[T](t, e, gpu, b)
					cv, read := l3Matrix[T](t, e, gpu, c)
					opts := linalg.RankOptions{Triangle: tri, Trans: tr}
					aa, bb := refTranspose(a, tr), refTranspose(b, tr)
					right := linalg.Trans
					ca, cb := al, be
					if herm {
						right = linalg.ConjTrans
						cb = complex(real(be), 0)
						if !two {
							ca = complex(real(al), 0)
						}
					}
					p := refScale(refMul(aa, refTranspose(bb, right)), ca)
					if two {
						other := ca
						if herm {
							other = cmplx.Conj(ca)
						}
						p = refAdd(p, refScale(refMul(bb, refTranspose(aa, right)), other))
					}
					want := refSelected(c, refAdd(p, refScale(original, cb)), opts, herm)
					if tri == linalg.Upper {
						s, err := e.NewStream(ctx)
						check(t, err)
						switch {
						case herm && two:
							check(t, o.HER2KAsync(ctx, s, cv, av, bv, alpha, real(be), opts))
						case herm:
							check(t, o.HERKAsync(ctx, s, cv, av, real(al), real(be), opts))
						case two:
							check(t, o.SYR2KAsync(ctx, s, cv, av, bv, alpha, beta, opts))
						default:
							check(t, o.SYRKExAsync(ctx, s, cv, av, alpha, beta, opts))
						}
						check(t, s.Synchronize(ctx))
						check(t, s.Close())
					} else {
						switch {
						case herm && two:
							check(t, o.HER2K(ctx, e, cv, av, bv, alpha, real(be), opts))
						case herm:
							check(t, o.HERK(ctx, e, cv, av, real(al), real(be), opts))
						case two:
							check(t, o.SYR2K(ctx, e, cv, av, bv, alpha, beta, opts))
						default:
							check(t, o.SYRKEx(ctx, e, cv, av, alpha, beta, opts))
						}
					}
					l3Compare[T](t, "rank", read(), want)
				}
			}
		}
	}
	// Construct a known solution and form its RHS using a general matrix
	// product, so the reference does not repeat the substitution algorithm.
	for _, side := range []linalg.Side{linalg.Left, linalg.Right} {
		for _, tri := range []linalg.Triangle{linalg.Lower, linalg.Upper} {
			for _, tr := range transposes {
				for _, diag := range []linalg.Diagonal{linalg.NonUnit, linalg.Unit} {
					a := refCast[T](refData(3, 3, 5))
					for i := 0; i < 3; i++ {
						a.v[i*3+i] += 4
					}
					storage, full := refStructured(a, tri, false, true, diag == linalg.Unit)
					full = refTranspose(full, tr)
					rows, cols := 3, 2
					if side == linalg.Right {
						rows, cols = 2, 3
					}
					x := refCast[T](refData(rows, cols, 3))
					var p refMatrix
					if side == linalg.Left {
						p = refMul(full, x)
					} else {
						p = refMul(x, full)
					}
					av, _ := l3Matrix[T](t, e, gpu, storage)
					bv, read := l3Matrix[T](t, e, gpu, x)
					opts := linalg.TriangularOptions{Side: side, Triangle: tri, Trans: tr, Diagonal: diag}
					if side == linalg.Left {
						check(t, o.TRMM(ctx, e, bv, av, alpha, opts))
					} else {
						s, err := e.NewStream(ctx)
						check(t, err)
						check(t, o.TRMMAsync(ctx, s, bv, av, alpha, opts))
						check(t, s.Synchronize(ctx))
						check(t, s.Close())
					}
					l3Compare[T](t, "trmm", read(), refScale(p, al))
					rhs := refScale(p, 1/al)
					rv, readRHS := l3Matrix[T](t, e, gpu, rhs)
					if side == linalg.Right {
						check(t, o.TRSMEx(ctx, e, rv, av, alpha, opts))
					} else {
						s, err := e.NewStream(ctx)
						check(t, err)
						check(t, o.TRSMExAsync(ctx, s, rv, av, alpha, opts))
						check(t, s.Synchronize(ctx))
						check(t, s.Close())
					}
					l3Compare[T](t, "trsm", readRHS(), x)
				}
			}
		}
	}
	// Zero alpha bypasses poisoned/singular inputs and beta=0 avoids reads.
	poison := refData(2, 2, 0)
	for i := range poison.v {
		poison.v[i] = complex(math.NaN(), math.NaN())
	}
	av, _ := l3Matrix[T](t, e, gpu, poison)
	bv, readB := l3Matrix[T](t, e, gpu, poison)
	cv, read := l3Matrix[T](t, e, gpu, poison)
	zero := refMatrix{2, 2, make([]complex128, 4)}
	check(t, o.GEMMEx(ctx, e, cv, av, bv, 0, 0, linalg.GEMMOptions{}))
	l3Compare[T](t, "zero gemm", read(), zero)
	check(t, o.TRMM(ctx, e, bv, av, 0, linalg.TriangularOptions{}))
	l3Compare[T](t, "zero trmm", readB(), zero)
	singular := refData(2, 2, 0)
	singular.v[0] = 0
	sv, _ := l3Matrix[T](t, e, gpu, singular)
	pv, readPoison := l3Matrix[T](t, e, gpu, poison)
	check(t, o.TRSMEx(ctx, e, pv, sv, 0, linalg.TriangularOptions{}))
	l3Compare[T](t, "zero trsm", readPoison(), zero)

	// Empty contraction dimensions scale the output even if alpha is NaN.
	emptyA, _ := l3Matrix[T](t, e, gpu, refData(2, 0, 0))
	emptyB, _ := l3Matrix[T](t, e, gpu, refData(0, 2, 0))
	c := refCast[T](refData(2, 2, 2))
	emptyC, readEmpty := l3Matrix[T](t, e, gpu, c)
	check(t, o.GEMMEx(ctx, e, emptyC, emptyA, emptyB, l3Cast[T](complex(math.NaN(), 0)), beta, linalg.GEMMOptions{}))
	l3Compare[T](t, "empty contraction", readEmpty(), refScale(c, be))

	// Exercise multiple GPU launch blocks and independent RHS lanes.
	wideA := refCast[T](refMatrix{2, 2, []complex128{2, 0, complex(1, .25), 3}})
	wideX := refCast[T](refData(2, 513, 2))
	wideAV, _ := l3Matrix[T](t, e, gpu, wideA)
	wideBV, readWide := l3Matrix[T](t, e, gpu, refScale(refMul(wideA, wideX), 1/al))
	check(t, o.TRSMEx(ctx, e, wideBV, wideAV, alpha, linalg.TriangularOptions{}))
	l3Compare[T](t, "multiple RHS blocks", readWide(), wideX)

	// The existing simple API is also registered on complex CUDA devices.
	simpleA := refCast[T](refData(2, 2, 1))
	simpleB := refCast[T](refData(2, 2, 2))
	sa, _ := l3Matrix[T](t, e, gpu, simpleA)
	sb, _ := l3Matrix[T](t, e, gpu, simpleB)
	sc, readSimple := l3Matrix[T](t, e, gpu, zero)
	check(t, o.GEMM(ctx, e, sc, sa, sb, alpha, 0))
	l3Compare[T](t, "legacy gemm", readSimple(), refScale(refMul(simpleA, simpleB), al))
	legacyRHS, readLegacy := l3Matrix[T](t, e, gpu, refMul(wideA, simpleB))
	check(t, o.TRSM(ctx, e, legacyRHS, wideAV, linalg.Lower, false))
	l3Compare[T](t, "legacy trsm", readLegacy(), simpleB)

	x := refCast[T](refData(2, 2, 3))
	xv, readX := l3Matrix[T](t, e, gpu, x)
	if err := o.TRSMEx(ctx, e, xv, sv, alpha, linalg.TriangularOptions{}); !errors.Is(err, linalg.ErrSingular) {
		t.Fatalf("singular: %v", err)
	}
	l3Compare[T](t, "singular unchanged", readX(), x)
	s, err := e.NewStream(ctx)
	check(t, err)
	check(t, o.TRSMExAsync(ctx, s, xv, sv, alpha, linalg.TriangularOptions{}))
	if err := s.Synchronize(ctx); !errors.Is(err, linalg.ErrSingular) {
		t.Fatalf("async singular: %v", err)
	}
	_ = s.Close()
	l3Compare[T](t, "async singular unchanged", readX(), x)
	if err := o.GEMMEx(ctx, e, av, av, bv, alpha, beta, linalg.GEMMOptions{}); !errors.Is(err, vector.ErrAliasing) {
		t.Fatalf("alias: %v", err)
	}
	if err := o.TRMM(ctx, e, xv, sv, alpha, linalg.TriangularOptions{Side: 8}); !errors.Is(err, linalg.ErrSide) {
		t.Fatalf("side: %v", err)
	}
}
