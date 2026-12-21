package spatial

import "math"

// Translation and Scaling create homogeneous affine transforms.
func Translation[T Float](v Vec3[T]) Mat4[T] {
	m := Identity4[T]()
	m[12], m[13], m[14] = v[0], v[1], v[2]
	return m
}
func Scaling[T Float](v Vec3[T]) Mat4[T] {
	m := Identity4[T]()
	m[0], m[5], m[10] = v[0], v[1], v[2]
	return m
}

// TRS returns T*R*S, so a point is scaled, rotated, then translated.
func TRS[T Float](position Vec3[T], rotation Quat[T], scale Vec3[T]) (Mat4[T], bool) {
	r, ok := rotation.Mat4()
	if !ok || !position.Finite() || !scale.Finite() {
		return Mat4[T]{}, false
	}
	m := Translation(position).Mul(r).Mul(Scaling(scale))
	return m, m.Finite()
}

// LookAtRH constructs the view of a right-handed camera looking down local -Z.
func LookAtRH[T Float](eye, target, up Vec3[T]) (Mat4[T], bool) {
	f, ok := target.Sub(eye).Normalize()
	if !ok {
		return Mat4[T]{}, false
	}
	u0, ok := up.Normalize()
	if !ok {
		return Mat4[T]{}, false
	}
	s, ok := f.Cross(u0).Normalize()
	if !ok {
		return Mat4[T]{}, false
	}
	u := s.Cross(f)
	m := Mat4FromRows(V4(s[0], s[1], s[2], -s.Dot(eye)), V4(u[0], u[1], u[2], -u.Dot(eye)), V4(-f[0], -f[1], -f[2], f.Dot(eye)), V4(T(0), T(0), T(0), T(1)))
	return m, m.Finite()
}

// PerspectiveRHZO uses a right-handed camera and depth in [0,1] after division.
// fovY is in radians, aspect is width/height, and 0 < near < far.
func PerspectiveRHZO[T Float](fovY, aspect, near, far T) (Mat4[T], bool) {
	if !IsFinite(fovY) || !IsFinite(aspect) || !IsFinite(near) || !IsFinite(far) || fovY <= 0 || float64(fovY) >= math.Pi || aspect <= 0 || near <= 0 || far <= near {
		return Mat4[T]{}, false
	}
	f := 1 / math.Tan(float64(fovY)/2)
	a, n, z := float64(aspect), float64(near), float64(far)
	m := Mat4[T]{T(f / a), 0, 0, 0, 0, T(f), 0, 0, 0, 0, T(z / (n - z)), -1, 0, 0, T(n * (z / (n - z))), 0}
	return m, m.Finite() && m[0] > 0 && m[5] > 0 && m[14] != 0
}
func OrthographicRHZO[T Float](left, right, bottom, top, near, far T) (Mat4[T], bool) {
	if !IsFinite(left) || !IsFinite(right) || !IsFinite(bottom) || !IsFinite(top) || !IsFinite(near) || !IsFinite(far) || right <= left || top <= bottom || near < 0 || far <= near {
		return Mat4[T]{}, false
	}
	l, r, b, t, n, f := float64(left), float64(right), float64(bottom), float64(top), float64(near), float64(far)
	m := Mat4[T]{T(2 / (r - l)), 0, 0, 0, 0, T(2 / (t - b)), 0, 0, 0, 0, T(1 / (n - f)), 0, T(-(r + l) / (r - l)), T(-(t + b) / (t - b)), T(n / (n - f)), 1}
	return m, m.Finite() && m[0] != 0 && m[5] != 0 && m[10] != 0
}
