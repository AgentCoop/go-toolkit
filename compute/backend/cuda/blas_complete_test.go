package cuda

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
	"math/cmplx"
	"os"
	"testing"
)

func TestNumericalBLASCompletion(t *testing.T) {
	ctx := context.Background()
	run := func(t *testing.T, e *compute.Execution, gpu bool) {
		t.Run("FP32", func(t *testing.T) { exerciseBLAS(t, e, gpu, linalg.Float32()) })
		t.Run("FP64", func(t *testing.T) { exerciseBLAS(t, e, gpu, linalg.Float64()) })
		t.Run("C64", func(t *testing.T) { exerciseBLAS(t, e, gpu, linalg.Complex64()) })
		t.Run("C128", func(t *testing.T) { exerciseBLAS(t, e, gpu, linalg.Complex128()) })
		x := numVector(t, e, gpu, []float32{16777216, 1, -16777216})
		y := numVector(t, e, gpu, []float32{1, 1, 1})
		d, err := vector.Float32().DSDOT(ctx, e, x, y)
		check(t, err)
		if d != 1 {
			t.Fatalf("DSDOT=%v", d)
		}
		f, err := vector.Float32().SDSDOT(ctx, e, x, y, 2)
		check(t, err)
		if f != 3 {
			t.Fatalf("SDSDOT=%v", f)
		}
		ss, err := e.NewStream(ctx)
		check(t, err)
		defer ss.Close()
		dout := numVector(t, e, gpu, []float64{-1})
		fout := numVector(t, e, gpu, []float32{-1})
		check(t, vector.Float32().DSDOTAsync(ctx, ss, x, y, dout))
		check(t, vector.Float32().SDSDOTAsync(ctx, ss, x, y, fout, 2))
		check(t, ss.Synchronize(ctx))
		if numRead(t, dout, gpu)[0] != 1 || numRead(t, fout, gpu)[0] != 3 {
			t.Fatal("mixed dot async")
		}

	}
	t.Run("CPU", func(t *testing.T) {
		rt, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
		check(t, err)
		defer rt.Close()
		infos, err := rt.Devices(ctx)
		check(t, err)
		d, err := rt.Open(ctx, infos[0].ID)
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

func exerciseBLAS[T vector.Number](t *testing.T, e *compute.Execution, gpu bool, o linalg.Operations[T]) {
	ctx := context.Background()
	v := vector.For[T]()
	makeVec := func(a []complex128) view.Vector[T] {
		data := make([]T, len(a))
		for i, x := range a {
			data[len(a)-1-i] = l3Cast[T](x)
		}
		rev, err := numVector(t, e, gpu, data).Reverse()
		check(t, err)
		return rev
	}
	readVec := func(x view.Vector[T]) []complex128 {
		reverse := gpu && x.Stride() < 0
		if reverse {
			var err error
			x, err = x.Reverse()
			check(t, err)
		}
		d := numRead(t, x, gpu)
		out := make([]complex128, len(d))
		for i, y := range d {
			idx := i
			if reverse {
				idx = len(d) - 1 - i
			}
			out[idx] = l3Wide(y)
		}
		return out
	}
	compare := func(label string, x view.Vector[T], want []complex128) {
		l3Compare[T](t, label, refMatrix{len(want), 1, readVec(x)}, refMatrix{len(want), 1, want})
	}
	cast := func(x complex128) complex128 { return l3Wide(l3Cast[T](x)) }
	x0 := []complex128{cast(-3 + 2i), cast(4), cast(1 - 2i)}
	y0 := []complex128{cast(2 - 1i), cast(-1 + 2i), cast(3)}
	x, y := makeVec(x0), makeVec(y0)
	abs1 := func(z complex128) float64 { return math.Abs(real(z)) + math.Abs(imag(z)) }
	asum := 0.0
	best := 0
	var dot, dc complex128
	norm := 0.0
	for i, z := range x0 {
		asum += abs1(z)
		if abs1(z) > abs1(x0[best]) {
			best = i
		}
		dot += z * y0[i]
		dc += cmplx.Conj(z) * y0[i]
		norm += cmplx.Abs(z) * cmplx.Abs(z)
	}
	a, err := v.ASUM(ctx, e, x)
	check(t, err)
	if math.Abs(a-asum) > 1e-5 {
		t.Fatalf("ASUM %v != %v", a, asum)
	}
	idx, err := v.IAMAX(ctx, e, x)
	check(t, err)
	if idx != best {
		t.Fatalf("IAMAX %d != %d", idx, best)
	}
	d, err := v.Dot(ctx, e, x, y)
	check(t, err)
	if cmplx.Abs(l3Wide(d)-dot) > 1e-4 {
		t.Fatalf("DOT %v != %v", d, dot)
	}
	d, err = v.DotConj(ctx, e, x, y)
	check(t, err)
	if cmplx.Abs(l3Wide(d)-dc) > 1e-4 {
		t.Fatalf("DOTC %v != %v", d, dc)
	}
	n, err := v.Norm2(ctx, e, x)
	check(t, err)
	if math.Abs(n-math.Sqrt(norm)) > 1e-5 {
		t.Fatalf("NRM2 %v", n)
	}
	s, err := e.NewStream(ctx)
	check(t, err)
	defer s.Close()
	out := numVector(t, e, gpu, []float64{-1})
	index := numVector(t, e, gpu, []int64{-1})
	dval := numVector(t, e, gpu, []T{0})
	check(t, v.ASUMAsync(ctx, s, x, out))
	check(t, v.IAMAXAsync(ctx, s, x, index))
	check(t, v.DotConjAsync(ctx, s, x, y, dval))
	check(t, s.Synchronize(ctx))
	if numRead(t, index, gpu)[0] != int64(best) || math.Abs(numRead(t, out, gpu)[0]-asum) > 1e-5 {
		t.Fatal("async absolute reductions")
	}
	compare("async dotc", dval, []complex128{dc})
	coeff := cast(.5 + .25i)
	check(t, v.ROTAsync(ctx, s, x, y, .75, l3Cast[T](coeff)))
	check(t, s.Synchronize(ctx))
	wx, wy := make([]complex128, 3), make([]complex128, 3)
	for i := range wx {
		wx[i] = .75*x0[i] + coeff*y0[i]
		wy[i] = .75*y0[i] - cmplx.Conj(coeff)*x0[i]
	}
	compare("rot x", x, wx)
	compare("rot y", y, wy)
	if !view.DTypeOf[T]().IsComplex() {
		check(t, v.ROTM(ctx, e, x, y, vector.ModifiedRotation{H11: 2, H12: 1, H21: -1, H22: 3}))
		xx, yy := make([]complex128, 3), make([]complex128, 3)
		for i := range xx {
			xx[i] = 2*wx[i] + wy[i]
			yy[i] = -wx[i] + 3*wy[i]
		}
		compare("rotm x", x, xx)
		compare("rotm y", y, yy)
	}
	// Level 1 complex CUDA coverage, including copy/scale/AXPY/swap.
	x, y = makeVec(x0), makeVec(y0)
	check(t, v.AXPY(ctx, e, y, x, l3Cast[T](2)))
	for i := range wy {
		wy[i] = y0[i] + 2*x0[i]
	}
	compare("axpy", y, wy)
	check(t, v.CopyAsync(ctx, s, x, y))
	check(t, v.ScaleAsync(ctx, s, x, l3Cast[T](2)))
	check(t, v.SwapAsync(ctx, s, x, y))
	check(t, s.Synchronize(ctx))
	compare("swap x", x, wy)
	for i := range wy {
		wy[i] *= 2
	}
	compare("swap y", y, wy)
	check(t, v.ScaleRealAsync(ctx, s, y, 2))
	check(t, s.Synchronize(ctx))
	for i := range wy {
		wy[i] *= 2
	}
	compare("real scale", y, wy)

	// Build each storage representation independently of the implementation.
	for _, tr := range []linalg.Triangle{linalg.Upper, linalg.Lower} {
		for _, herm := range []bool{false, true} {
			full := refMatrix{3, 3, []complex128{cast(2), cast(3 + 2i), 0, cast(3 + 2i), cast(4), cast(5 - 1i), 0, cast(5 - 1i), cast(6)}}
			if herm {
				for i := 0; i < 3; i++ {
					for j := 0; j < i; j++ {
						if tr == linalg.Upper {
							full.v[i*3+j] = cmplx.Conj(full.v[j*3+i])
						} else {
							full.v[j*3+i] = cmplx.Conj(full.v[i*3+j])
						}
					}
				}
			}
			poison := complex(math.NaN(), 0)
			storage := refMatrix{3, 3, make([]complex128, 9)}
			band := refMatrix{2, 3, make([]complex128, 6)}
			for i := range band.v {
				band.v[i] = poison
			}
			var packed []complex128
			for j := 0; j < 3; j++ {
				for i := 0; i < 3; i++ {
					if selected(tr, i, j) {
						val := full.at(i, j)
						storage.v[i*3+j] = val
						packed = append(packed, val)
						if i-j <= 1 && j-i <= 1 {
							row := i - j
							if tr == linalg.Upper {
								row++
							}
							band.v[row*3+j] = val
						}
					} else {
						storage.v[i*3+j] = poison
					}
				}
			}
			av, readA := l3Matrix[T](t, e, gpu, storage)
			bv, _ := l3Matrix[T](t, e, gpu, band)
			pv := makeVec(packed)
			x = makeVec(x0)
			want := refMul(full, refMatrix{3, 1, x0}).v
			for mode := 0; mode < 3; mode++ {
				y = makeVec([]complex128{poison, poison, poison})
				if herm {
					switch mode {
					case 0:
						check(t, o.HEMV(ctx, e, y, av, x, 1, 0, tr))
					case 1:
						check(t, o.HBMVAsync(ctx, s, y, bv, x, 1, 1, 0, tr))
					case 2:
						check(t, o.HPMV(ctx, e, y, pv, x, 1, 0, tr))
					}
				}
				if !herm {
					switch mode {
					case 0:
						check(t, o.SYMV(ctx, e, y, av, x, 1, 0, tr))
					case 1:
						check(t, o.SBMVAsync(ctx, s, y, bv, x, 1, 1, 0, tr))
					case 2:
						check(t, o.SPMV(ctx, e, y, pv, x, 1, 0, tr))
					}
				}
				check(t, s.Synchronize(ctx))
				compare("structured mv", y, want)
			}
			for _, two := range []bool{false, true} {
				av, readA = l3Matrix[T](t, e, gpu, storage)
				pv = makeVec(packed)
				y = makeVec(y0)
				if herm {
					if two {
						check(t, o.HER2(ctx, e, av, x, y, 1, tr))
						check(t, o.HPR2Async(ctx, s, pv, x, y, 1, tr))
					} else {
						check(t, o.HER(ctx, e, av, x, 1, tr))
						check(t, o.HPRAsync(ctx, s, pv, x, 1, tr))
					}
				} else {
					if two {
						check(t, o.SYR2(ctx, e, av, x, y, 1, tr))
						check(t, o.SPR2Async(ctx, s, pv, x, y, 1, tr))
					} else {
						check(t, o.SYR(ctx, e, av, x, 1, tr))
						check(t, o.SPRAsync(ctx, s, pv, x, 1, tr))
					}
				}
				check(t, s.Synchronize(ctx))
				wantA := refMatrix{3, 3, append([]complex128(nil), storage.v...)}
				var wantPacked []complex128
				for j := 0; j < 3; j++ {
					for i := 0; i < 3; i++ {
						if selected(tr, i, j) {
							yy := x0
							if two {
								yy = y0
							}
							a, b := yy[j], x0[j]
							if herm {
								a, b = cmplx.Conj(a), cmplx.Conj(b)
							}
							delta := x0[i] * a
							if two {
								delta += y0[i] * b
							}
							val := storage.at(i, j) + delta
							if herm && i == j {
								val = complex(real(val), 0)
							}
							wantA.v[i*3+j] = val
							wantPacked = append(wantPacked, val)
						}
					}
				}
				l3Compare[T](t, "rank", readA(), wantA)
				compare("packed rank", pv, wantPacked)
			}
			// Triangular multiplication and solve use the original stored triangle.
			av, _ = l3Matrix[T](t, e, gpu, storage)
			pv = makeVec(packed)
			for _, trans := range []linalg.Transpose{linalg.NoTrans, linalg.Trans, linalg.ConjTrans} {
				for _, diag := range []linalg.Diagonal{linalg.NonUnit, linalg.Unit} {
					tri := refMatrix{3, 3, make([]complex128, 9)}
					for i := 0; i < 3; i++ {
						for j := 0; j < 3; j++ {
							if selected(tr, i, j) {
								tri.v[i*3+j] = storage.at(i, j)
								if i == j && diag == linalg.Unit {
									tri.v[i*3+j] = 1
								}
							}
						}
					}
					want := refMul(refTranspose(tri, trans), refMatrix{3, 1, x0}).v
					for mode := 0; mode < 3; mode++ {
						x = makeVec(x0)
						switch mode {
						case 0:
							check(t, o.TRMV(ctx, e, x, av, tr, trans, diag))
						case 1:
							check(t, o.TBMVAsync(ctx, s, x, bv, 1, tr, trans, diag))
						case 2:
							check(t, o.TPMV(ctx, e, x, pv, tr, trans, diag))
						}
						check(t, s.Synchronize(ctx))
						compare("triangular mv", x, want)
						switch mode {
						case 0:
							check(t, o.TRSVEx(ctx, e, x, av, tr, trans, diag))
						case 1:
							check(t, o.TBSVAsync(ctx, s, x, bv, 1, tr, trans, diag))
						case 2:
							check(t, o.TPSV(ctx, e, x, pv, tr, trans, diag))
						}
						check(t, s.Synchronize(ctx))
						compare("triangular sv", x, x0)
					}
				}
			}
		}
	}
	// General rectangular band product, including conjugate transpose.
	full := refMatrix{2, 3, []complex128{cast(2 + 1i), cast(3), 0, cast(4), cast(5 - 1i), cast(6)}}
	band := refMatrix{3, 3, []complex128{0, full.at(0, 1), full.at(1, 2), full.at(0, 0), full.at(1, 1), 0, full.at(1, 0), 0, 0}}
	b, _ := l3Matrix[T](t, e, gpu, band)
	aMat, readA := l3Matrix[T](t, e, gpu, full)
	for _, trans := range []linalg.Transpose{linalg.NoTrans, linalg.Trans, linalg.ConjTrans} {
		op := refTranspose(full, trans)
		xx := x0[:op.c]
		x = makeVec(xx)
		y = makeVec(make([]complex128, op.r))
		check(t, o.GBMV(ctx, e, y, b, x, 2, 1, 1, 1, 0, trans))
		compare("GBMV", y, refMul(op, refMatrix{op.c, 1, xx}).v)
		check(t, o.GEMVExAsync(ctx, s, y, aMat, x, 1, 0, trans))
		check(t, s.Synchronize(ctx))
		compare("GEMVEx", y, refMul(op, refMatrix{op.c, 1, xx}).v)
	}
	x = makeVec(x0[:2])
	y = makeVec(y0)
	check(t, o.GERC(ctx, e, aMat, x, y, 1))
	expected := refMatrix{2, 3, append([]complex128(nil), full.v...)}
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			expected.v[i*3+j] += x0[i] * cmplx.Conj(y0[j])
		}
	}
	l3Compare[T](t, "GERC", readA(), expected)
	// A singular packed solve must not mutate the RHS.
	x = makeVec(x0)
	sing := makeVec([]complex128{0, 1, 2, 0, 3, 4})
	if err := o.TPSV(ctx, e, x, sing, linalg.Upper, linalg.NoTrans, linalg.NonUnit); !errors.Is(err, linalg.ErrSingular) {
		t.Fatalf("singular: %v", err)
	}
	compare("singular RHS", x, x0)
	// A unit diagonal ignores stored diagonal, including zero.
	check(t, o.TPSV(ctx, e, x, sing, linalg.Upper, linalg.NoTrans, linalg.Unit))
	// Validate bandwidth and partial alias before submission.
	if err := o.TBMV(ctx, e, x, b, 9, linalg.Upper, linalg.NoTrans, linalg.NonUnit); !errors.Is(err, linalg.ErrBandwidth) {
		t.Fatalf("band validation %v", err)
	}
	if err := v.ROT(ctx, e, x, x, 1, 0); !errors.Is(err, vector.ErrAliasing) {
		t.Fatalf("rotation alias %v", err)
	}
}

func TestBLASRotationParameters(t *testing.T) {
	r := vector.ROTG(3.0, 4.0)
	if math.Abs(r.C*3+r.S*4-r.R) > 1e-12 || math.Abs(r.C*4-r.S*3) > 1e-12 {
		t.Fatalf("ROTG: %+v", r)
	}
	c := vector.ROTG(complex(3., 2.), complex(-1., 4.))
	if cmplx.Abs(complex(c.C, 0)*(3+2i)+c.S*(-1+4i)-c.R) > 1e-12 || cmplx.Abs(complex(c.C, 0)*(-1+4i)-cmplx.Conj(c.S)*(3+2i)) > 1e-12 {
		t.Fatalf("complex ROTG: %+v", c)
	}
	for _, p := range [][4]float64{{2, 3, 4, 5}, {3, 2, 5, 1}, {1e-20, 2e-20, 3, 4}, {1e20, 2e20, 4, 3}} {
		d1, d2, x, h, err := vector.ROTMG(p[0], p[1], p[2], p[3])
		check(t, err)
		if math.Abs(h.H21*p[2]+h.H22*p[3]) > 1e-8*math.Max(1, math.Abs(h.H21*p[2])) || math.Abs(h.H11*p[2]+h.H12*p[3]-x) > 1e-8*math.Max(1, math.Abs(x)) || d1 < 0 || d2 < 0 {
			t.Fatalf("ROTMG: %v %v %v %+v", d1, d2, x, h)
		}
	}
}
