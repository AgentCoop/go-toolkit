package spatial

import "math"

// Quat stores a Hamilton quaternion as X,Y,Z,W (imaginary vector, real scalar).
// A unit quaternion represents an active right-handed rotation. Mul composes
// rotations: q.Mul(r) applies r first, then q.
type Quat[T Float] [4]T

func Q[T Float](x, y, z, w T) Quat[T]        { return Quat[T]{x, y, z, w} }
func IdentityQuat[T Float]() Quat[T]         { return Q(T(0), T(0), T(0), T(1)) }
func (q Quat[T]) Vec4() Vec4[T]              { return Vec4[T](q) }
func (q Quat[T]) Dot(r Quat[T]) T            { return q.Vec4().Dot(r.Vec4()) }
func (q Quat[T]) Norm() T                    { return q.Vec4().Length() }
func (q Quat[T]) Normalize() (Quat[T], bool) { v, ok := q.Vec4().Normalize(); return Quat[T](v), ok }
func (q Quat[T]) Conjugate() Quat[T]         { return Q(-q[0], -q[1], -q[2], q[3]) }
func (q Quat[T]) Neg() Quat[T]               { return Quat[T](q.Vec4().Neg()) }
func (q Quat[T]) Mul(r Quat[T]) Quat[T] {
	a, b := q.Vec4().XYZ(), r.Vec4().XYZ()
	v := b.Scale(q[3]).Add(a.Scale(r[3])).Add(a.Cross(b))
	return Q(v[0], v[1], v[2], q[3]*r[3]-a.Dot(b))
}
func (q Quat[T]) Inverse() (Quat[T], bool) {
	if !q.Vec4().Finite() {
		return Quat[T]{}, false
	}
	m := max(math.Abs(float64(q[0])), math.Abs(float64(q[1])), math.Abs(float64(q[2])), math.Abs(float64(q[3])))
	if m == 0 {
		return Quat[T]{}, false
	}
	a, b, c, d := float64(q[0])/m, float64(q[1])/m, float64(q[2])/m, float64(q[3])/m
	n := a*a + b*b + c*c + d*d
	r := Q(T((-a/n)/m), T((-b/n)/m), T((-c/n)/m), T((d/n)/m))
	return r, r.Vec4().Finite() && r != Quat[T]{}
}
func QuatAxisAngle[T Float](axis Vec3[T], angle T) (Quat[T], bool) {
	v, ok := axis.Normalize()
	if !ok || !IsFinite(angle) {
		return Quat[T]{}, false
	}
	s, c := math.Sincos(float64(angle) / 2)
	return Q(v[0]*T(s), v[1]*T(s), v[2]*T(s), T(c)).Normalize()
}

// QuatEulerXYZ produces an extrinsic X, then Y, then Z rotation in radians.
func QuatEulerXYZ[T Float](x, y, z T) (Quat[T], bool) {
	a, ok := QuatAxisAngle(V3(T(1), T(0), T(0)), x)
	if !ok {
		return Quat[T]{}, false
	}
	b, ok := QuatAxisAngle(V3(T(0), T(1), T(0)), y)
	if !ok {
		return Quat[T]{}, false
	}
	c, ok := QuatAxisAngle(V3(T(0), T(0), T(1)), z)
	if !ok {
		return Quat[T]{}, false
	}
	return c.Mul(b).Mul(a).Normalize()
}
func (q Quat[T]) Rotate(v Vec3[T]) (Vec3[T], bool) {
	n, ok := q.Normalize()
	if !ok || !v.Finite() {
		return Vec3[T]{}, false
	}
	u := n.Vec4().XYZ()
	t := u.Cross(v).Scale(2)
	r := v.Add(t.Scale(n[3])).Add(u.Cross(t))
	return r, r.Finite()
}
func (q Quat[T]) Mat3() (Mat3[T], bool) {
	n, ok := q.Normalize()
	if !ok {
		return Mat3[T]{}, false
	}
	x, y, z, w := n[0], n[1], n[2], n[3]
	return Mat3FromRows(V3(1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)), V3(2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)), V3(2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))), true
}
func (q Quat[T]) Mat4() (Mat4[T], bool) {
	m, ok := q.Mat3()
	if !ok {
		return Mat4[T]{}, false
	}
	return m.Mat4(), true
}

// Slerp interpolates unit rotations along the shortest arc. t is in [0,1].
func (q Quat[T]) Slerp(r Quat[T], t T) (Quat[T], bool) {
	a, ok := q.Normalize()
	if !ok || !IsFinite(t) || t < 0 || t > 1 {
		return Quat[T]{}, false
	}
	b, ok := r.Normalize()
	if !ok {
		return Quat[T]{}, false
	}
	dot := a.Dot(b)
	if dot < 0 {
		b = b.Neg()
		dot = -dot
	}
	dot = clamp(dot, T(0), T(1))
	if dot > T(0.9995) {
		return Quat[T](a.Vec4().Lerp(b.Vec4(), t)).Normalize()
	}
	theta := math.Acos(float64(dot))
	s := math.Sin(theta)
	v := a.Vec4().Scale(T(math.Sin((1-float64(t))*theta) / s)).Add(b.Vec4().Scale(T(math.Sin(float64(t)*theta) / s)))
	return Quat[T](v).Normalize()
}

// QuatFromRotationMatrix converts a proper orthonormal rotation matrix.
// tolerance controls the allowed orthogonality and determinant error.
func QuatFromRotationMatrix[T Float](m Mat3[T], tolerance T) (Quat[T], bool) {
	if !m.Finite() || !IsFinite(tolerance) || tolerance <= 0 || tolerance >= 1 {
		return Quat[T]{}, false
	}
	gram := m.Transpose().Mul(m)
	identity := Identity3[T]()
	for i, v := range gram {
		if math.Abs(float64(v-identity[i])) > float64(tolerance) {
			return Quat[T]{}, false
		}
	}
	if math.Abs(float64(m.Determinant()-1)) > float64(tolerance) {
		return Quat[T]{}, false
	}
	a, b, c := float64(m.At(0, 0)), float64(m.At(1, 1)), float64(m.At(2, 2))
	var x, y, z, w float64
	at := func(r, c int) float64 { return float64(m.At(r, c)) }
	switch {
	case a+b+c > 0:
		s := 2 * math.Sqrt(a+b+c+1)
		w = s / 4
		x = (at(2, 1) - at(1, 2)) / s
		y = (at(0, 2) - at(2, 0)) / s
		z = (at(1, 0) - at(0, 1)) / s
	case a > b && a > c:
		s := 2 * math.Sqrt(1+a-b-c)
		w = (at(2, 1) - at(1, 2)) / s
		x = s / 4
		y = (at(0, 1) + at(1, 0)) / s
		z = (at(0, 2) + at(2, 0)) / s
	case b > c:
		s := 2 * math.Sqrt(1+b-a-c)
		w = (at(0, 2) - at(2, 0)) / s
		x = (at(0, 1) + at(1, 0)) / s
		y = s / 4
		z = (at(1, 2) + at(2, 1)) / s
	default:
		s := 2 * math.Sqrt(1+c-a-b)
		w = (at(1, 0) - at(0, 1)) / s
		x = (at(0, 2) + at(2, 0)) / s
		y = (at(1, 2) + at(2, 1)) / s
		z = s / 4
	}
	return Q(T(x), T(y), T(z), T(w)).Normalize()
}

// AxisAngle returns the shortest equivalent axis/angle (angle in [0,pi]).
// Identity returns the X axis and zero angle.
func (q Quat[T]) AxisAngle() (Vec3[T], T, bool) {
	n, ok := q.Normalize()
	if !ok {
		return Vec3[T]{}, 0, false
	}
	if n[3] < 0 {
		n = n.Neg()
	}
	v := n.Vec4().XYZ()
	axis, ok := v.Normalize()
	if !ok {
		return V3(T(1), T(0), T(0)), 0, true
	}
	return axis, T(2 * math.Atan2(float64(v.Length()), float64(n[3]))), true
}
