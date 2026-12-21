package spatial

import (
	"math"
	"math/rand"
	"testing"
)

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol }
func assertVec3[T Float](t *testing.T, a, b Vec3[T], tol float64) {
	t.Helper()
	for i := range a {
		if !near(float64(a[i]), float64(b[i]), tol) {
			t.Fatalf("vector: got %v want %v", a, b)
		}
	}
}
func assertMat4[T Float](t *testing.T, a, b Mat4[T], tol float64) {
	t.Helper()
	for i := range a {
		if !near(float64(a[i]), float64(b[i]), tol) {
			t.Fatalf("matrix mismatch at %d: got %v want %v", i, a, b)
		}
	}
}

func TestVectors(t *testing.T) {
	a := V3(1., 2., 3.)
	b := V3(4., 5., 6.)
	if a.Dot(b) != 32 || a.Cross(b) != V3(-3., 6., -3.) || V2(2., 3.).Cross(V2(4., 5.)) != -2 {
		t.Fatal("vector arithmetic")
	}
	if v, ok := V3(3., 4., 0.).Normalize(); !ok || !near(float64(v.Length()), 1, 1e-12) {
		t.Fatal(v, ok)
	}
	if _, ok := (Vec3[float64]{}).Normalize(); ok {
		t.Fatal("zero normalization")
	}
	if _, ok := V3(math.Inf(1), 0., 0.).Normalize(); ok {
		t.Fatal("nonfinite normalization")
	}
	if v, ok := V3(math.MaxFloat64, math.MaxFloat64, 0.).Normalize(); !ok || !near(v.Length(), 1, 1e-14) {
		t.Fatal(v, ok)
	}
	if v, ok := V4(float32(1e-30), 0, 0, 0).Normalize(); !ok || v != V4(float32(1), 0, 0, 0) {
		t.Fatal(v, ok)
	}
	if v, ok := V4(2., 4., 6., 2.).Project(); !ok || v != V3(1., 2., 3.) {
		t.Fatal(v, ok)
	}
	if _, ok := V4(1., 2., 3., 0.).Project(); ok {
		t.Fatal("project at infinity")
	}
	if a, ok := V3(1., 0., 0.).Angle(V3(0., 1., 0.)); !ok || !near(a, math.Pi/2, 1e-14) {
		t.Fatal(a, ok)
	}
}
func TestMatrixInverse(t *testing.T) {
	a := Mat2FromRows(V2(4., 7.), V2(2., 6.))
	if !near(a.Determinant(), 10, 1e-12) {
		t.Fatal(a.Determinant())
	}
	inv, ok := a.Inverse()
	if !ok {
		t.Fatal("inverse failed")
	}
	for i, v := range a.Mul(inv) {
		if !near(v, Identity2[float64]()[i], 1e-12) {
			t.Fatal(a.Mul(inv))
		}
	}
	m := Mat3FromRows(V3(1., 2., 3.), V3(0., 1., 4.), V3(5., 6., 0.))
	if !near(m.Determinant(), 1, 1e-12) {
		t.Fatal(m.Determinant())
	}
	mi, ok := m.Inverse()
	if !ok {
		t.Fatal("inverse failed")
	}
	for i, v := range m.Mul(mi) {
		if !near(v, Identity3[float64]()[i], 1e-12) {
			t.Fatal(m.Mul(mi))
		}
	}
	if _, ok := (Mat4[float64]{}).Inverse(); ok {
		t.Fatal("singular matrix accepted")
	}
	r := rand.New(rand.NewSource(42))
	for k := 0; k < 200; k++ {
		var a Mat4[float64]
		for i := range a {
			a[i] = 2*r.Float64() - 1
		}
		for i := 0; i < 4; i++ {
			a.Set(i, i, a.At(i, i)+3)
		}
		b, ok := a.Inverse()
		if !ok {
			t.Fatal(k)
		}
		assertMat4(t, a.Mul(b), Identity4[float64](), 1e-12)
		assertMat4(t, b.Mul(a), Identity4[float64](), 1e-12)
	}
}
func TestQuaternionAndTRS(t *testing.T) {
	q, ok := QuatAxisAngle(V3(0., 0., 1.), math.Pi/2)
	if !ok {
		t.Fatal("axis angle")
	}
	v, ok := q.Rotate(V3(1., 0., 0.))
	if !ok {
		t.Fatal("rotate")
	}
	assertVec3(t, v, V3(0., 1., 0.), 1e-12)
	m, ok := q.Mat4()
	if !ok {
		t.Fatal("quat matrix")
	}
	assertVec3(t, m.TransformDirection(V3(1., 0., 0.)), v, 1e-12)
	rt, ok := QuatFromRotationMatrix(m.Linear(), 1e-12)
	if !ok || math.Abs(q.Dot(rt)) < 1-1e-12 {
		t.Fatal(rt, ok)
	}
	axis, angle, ok := q.AxisAngle()
	if !ok || !near(angle, math.Pi/2, 1e-12) {
		t.Fatal(axis, angle, ok)
	}
	assertVec3(t, axis, V3(0., 0., 1.), 1e-12)
	inv, ok := q.Inverse()
	if !ok || math.Abs(q.Mul(inv)[3]-1) > 1e-12 {
		t.Fatal(inv, ok)
	}
	s, ok := IdentityQuat[float64]().Slerp(q, 0.5)
	if !ok {
		t.Fatal("slerp")
	}
	u, ok := s.Rotate(V3(1., 0., 0.))
	if !ok {
		t.Fatal("rotate")
	}
	assertVec3(t, u, V3(math.Sqrt(0.5), math.Sqrt(0.5), 0.), 1e-12)
	s, ok = q.Slerp(q.Neg(), 0.5)
	if !ok || math.Abs(q.Dot(s)) < 1-1e-12 {
		t.Fatal("antipodal")
	}
	trs, ok := TRS(V3(10., 0., 0.), q, V3(2., 3., 4.))
	if !ok {
		t.Fatal("TRS")
	}
	p, ok := trs.TransformPoint(V3(1., 0., 0.))
	if !ok {
		t.Fatal("point")
	}
	assertVec3(t, p, V3(10., 2., 0.), 1e-12)
	n, ok := trs.NormalMatrix()
	if !ok {
		t.Fatal("normal")
	}
	if math.Abs(n.MulVec(V3(0., 1., 0.)).Dot(trs.TransformDirection(V3(1., 0., 0.)))) > 1e-12 {
		t.Fatal("normal not perpendicular")
	}
	if _, ok := QuatAxisAngle(Vec3[float64]{}, 1); ok {
		t.Fatal("zero axis")
	}
	if _, ok := (Quat[float64]{}).Mat4(); ok {
		t.Fatal("zero quaternion")
	}
}
func TestProjectionAndView(t *testing.T) {
	p, ok := PerspectiveRHZO(math.Pi/2, 2., 0.5, 100.)
	if !ok {
		t.Fatal("perspective")
	}
	nearPoint, ok := p.TransformPoint(V3(0., 0., -0.5))
	if !ok || math.Abs(nearPoint[2]) > 1e-12 {
		t.Fatal(nearPoint)
	}
	farPoint, ok := p.TransformPoint(V3(0., 0., -100.))
	if !ok || !near(farPoint[2], 1, 1e-12) {
		t.Fatal(farPoint)
	}
	edge, ok := p.TransformPoint(V3(2., 1., -1.))
	if !ok || !near(edge[0], 1, 1e-12) || !near(edge[1], 1, 1e-12) {
		t.Fatal(edge)
	}
	o, ok := OrthographicRHZO(-2., 2., -1., 1., 0.5, 100.)
	if !ok {
		t.Fatal("ortho")
	}
	v, ok := o.TransformPoint(V3(2., 1., -100.))
	if !ok {
		t.Fatal("point")
	}
	assertVec3(t, v, V3(1., 1., 1.), 1e-12)
	view, ok := LookAtRH(V3(0., 0., 5.), V3(0., 0., 0.), V3(0., 1., 0.))
	if !ok {
		t.Fatal("lookat")
	}
	v, ok = view.TransformPoint(V3(0., 0., 0.))
	if !ok {
		t.Fatal("view point")
	}
	assertVec3(t, v, V3(0., 0., -5.), 1e-12)
	if _, ok := LookAtRH(V3(0., 0., 0.), V3(0., 0., 0.), V3(0., 1., 0.)); ok {
		t.Fatal("coincident lookat")
	}
	if _, ok := LookAtRH(V3(0., 0., 1.), V3(0., 0., 0.), V3(0., 0., 1.)); ok {
		t.Fatal("parallel up")
	}
	if _, ok := PerspectiveRHZO(1., 0., 0.1, 10.); ok {
		t.Fatal("zero aspect")
	}
	if _, ok := OrthographicRHZO(0., 0., 0., 1., 0.1, 10.); ok {
		t.Fatal("zero width")
	}
}
func TestFloat32(t *testing.T) {
	q, ok := QuatEulerXYZ(float32(0.3), 0.7, 1.1)
	if !ok {
		t.Fatal("quat")
	}
	m, ok := TRS(V3(float32(1), 2, 3), q, V3(float32(1), 2, 3))
	if !ok {
		t.Fatal("TRS")
	}
	inv, ok := m.Inverse()
	if !ok {
		t.Fatal("inverse")
	}
	assertMat4(t, m.Mul(inv), Identity4[float32](), 1e-5)
}
