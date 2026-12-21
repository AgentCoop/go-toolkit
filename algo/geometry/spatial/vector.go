package spatial

import "math"

// Vec2, Vec3 and Vec4 are value types without heap-backed storage.
// The components are in X,Y,Z,W order.
type Vec2[T Float] [2]T
type Vec3[T Float] [3]T
type Vec4[T Float] [4]T

func V2[T Float](x, y T) Vec2[T]       { return Vec2[T]{x, y} }
func V3[T Float](x, y, z T) Vec3[T]    { return Vec3[T]{x, y, z} }
func V4[T Float](x, y, z, w T) Vec4[T] { return Vec4[T]{x, y, z, w} }

func (v Vec2[T]) X() T { return v[0] }
func (v Vec2[T]) Y() T { return v[1] }
func (v Vec3[T]) X() T { return v[0] }
func (v Vec3[T]) Y() T { return v[1] }
func (v Vec3[T]) Z() T { return v[2] }
func (v Vec4[T]) X() T { return v[0] }
func (v Vec4[T]) Y() T { return v[1] }
func (v Vec4[T]) Z() T { return v[2] }
func (v Vec4[T]) W() T { return v[3] }

func (v Vec2[T]) Add(w Vec2[T]) Vec2[T] { return V2(v[0]+w[0], v[1]+w[1]) }
func (v Vec2[T]) Sub(w Vec2[T]) Vec2[T] { return V2(v[0]-w[0], v[1]-w[1]) }
func (v Vec2[T]) Scale(s T) Vec2[T]     { return V2(v[0]*s, v[1]*s) }
func (v Vec2[T]) Mul(w Vec2[T]) Vec2[T] { return V2(v[0]*w[0], v[1]*w[1]) }
func (v Vec2[T]) Neg() Vec2[T]          { return v.Scale(-1) }
func (v Vec2[T]) Dot(w Vec2[T]) T       { return v[0]*w[0] + v[1]*w[1] }

// Cross returns the signed Z component of the 2D cross product.
func (v Vec2[T]) Cross(w Vec2[T]) T           { return v[0]*w[1] - v[1]*w[0] }
func (v Vec2[T]) Perp() Vec2[T]               { return V2(-v[1], v[0]) }
func (v Vec2[T]) LengthSquared() T            { return v.Dot(v) }
func (v Vec2[T]) Length() T                   { return T(math.Hypot(float64(v[0]), float64(v[1]))) }
func (v Vec2[T]) Distance(w Vec2[T]) T        { return v.Sub(w).Length() }
func (v Vec2[T]) Lerp(w Vec2[T], t T) Vec2[T] { return v.Scale(1 - t).Add(w.Scale(t)) }
func (v Vec2[T]) Finite() bool                { return IsFinite(v[0]) && IsFinite(v[1]) }
func (v Vec2[T]) Normalize() (Vec2[T], bool) {
	if !v.Finite() {
		return Vec2[T]{}, false
	}
	m := max(math.Abs(float64(v[0])), math.Abs(float64(v[1])))
	if m == 0 {
		return Vec2[T]{}, false
	}
	x, y := float64(v[0])/m, float64(v[1])/m
	n := math.Hypot(x, y)
	return V2(T(x/n), T(y/n)), true
}

func (v Vec3[T]) Add(w Vec3[T]) Vec3[T] { return V3(v[0]+w[0], v[1]+w[1], v[2]+w[2]) }
func (v Vec3[T]) Sub(w Vec3[T]) Vec3[T] { return V3(v[0]-w[0], v[1]-w[1], v[2]-w[2]) }
func (v Vec3[T]) Scale(s T) Vec3[T]     { return V3(v[0]*s, v[1]*s, v[2]*s) }
func (v Vec3[T]) Mul(w Vec3[T]) Vec3[T] { return V3(v[0]*w[0], v[1]*w[1], v[2]*w[2]) }
func (v Vec3[T]) Neg() Vec3[T]          { return v.Scale(-1) }
func (v Vec3[T]) Dot(w Vec3[T]) T       { return v[0]*w[0] + v[1]*w[1] + v[2]*w[2] }
func (v Vec3[T]) Cross(w Vec3[T]) Vec3[T] {
	return V3(v[1]*w[2]-v[2]*w[1], v[2]*w[0]-v[0]*w[2], v[0]*w[1]-v[1]*w[0])
}
func (v Vec3[T]) LengthSquared() T { return v.Dot(v) }
func (v Vec3[T]) Length() T {
	return T(math.Hypot(math.Hypot(float64(v[0]), float64(v[1])), float64(v[2])))
}
func (v Vec3[T]) Distance(w Vec3[T]) T        { return v.Sub(w).Length() }
func (v Vec3[T]) Lerp(w Vec3[T], t T) Vec3[T] { return v.Scale(1 - t).Add(w.Scale(t)) }
func (v Vec3[T]) Finite() bool                { return IsFinite(v[0]) && IsFinite(v[1]) && IsFinite(v[2]) }
func (v Vec3[T]) Normalize() (Vec3[T], bool) {
	if !v.Finite() {
		return Vec3[T]{}, false
	}
	m := max(math.Abs(float64(v[0])), math.Abs(float64(v[1])), math.Abs(float64(v[2])))
	if m == 0 {
		return Vec3[T]{}, false
	}
	x, y, z := float64(v[0])/m, float64(v[1])/m, float64(v[2])/m
	n := math.Hypot(math.Hypot(x, y), z)
	return V3(T(x/n), T(y/n), T(z/n)), true
}

// Angle returns the angle between nonzero finite vectors in radians.
func (v Vec3[T]) Angle(w Vec3[T]) (T, bool) {
	a, ok := v.Normalize()
	if !ok {
		return 0, false
	}
	b, ok := w.Normalize()
	if !ok {
		return 0, false
	}
	return T(math.Atan2(float64(a.Cross(b).Length()), float64(a.Dot(b)))), true
}

// Reflect returns the reflection of v about a unit normal.
func (v Vec3[T]) Reflect(unitNormal Vec3[T]) Vec3[T] {
	return v.Sub(unitNormal.Scale(2 * v.Dot(unitNormal)))
}
func (v Vec3[T]) Vec4(w T) Vec4[T] { return V4(v[0], v[1], v[2], w) }

func (v Vec4[T]) Add(w Vec4[T]) Vec4[T] { return V4(v[0]+w[0], v[1]+w[1], v[2]+w[2], v[3]+w[3]) }
func (v Vec4[T]) Sub(w Vec4[T]) Vec4[T] { return V4(v[0]-w[0], v[1]-w[1], v[2]-w[2], v[3]-w[3]) }
func (v Vec4[T]) Scale(s T) Vec4[T]     { return V4(v[0]*s, v[1]*s, v[2]*s, v[3]*s) }
func (v Vec4[T]) Mul(w Vec4[T]) Vec4[T] { return V4(v[0]*w[0], v[1]*w[1], v[2]*w[2], v[3]*w[3]) }
func (v Vec4[T]) Neg() Vec4[T]          { return v.Scale(-1) }
func (v Vec4[T]) Dot(w Vec4[T]) T       { return v[0]*w[0] + v[1]*w[1] + v[2]*w[2] + v[3]*w[3] }
func (v Vec4[T]) LengthSquared() T      { return v.Dot(v) }
func (v Vec4[T]) Length() T {
	return T(math.Hypot(math.Hypot(float64(v[0]), float64(v[1])), math.Hypot(float64(v[2]), float64(v[3]))))
}
func (v Vec4[T]) Distance(w Vec4[T]) T        { return v.Sub(w).Length() }
func (v Vec4[T]) Lerp(w Vec4[T], t T) Vec4[T] { return v.Scale(1 - t).Add(w.Scale(t)) }
func (v Vec4[T]) Finite() bool {
	return IsFinite(v[0]) && IsFinite(v[1]) && IsFinite(v[2]) && IsFinite(v[3])
}
func (v Vec4[T]) Normalize() (Vec4[T], bool) {
	if !v.Finite() {
		return Vec4[T]{}, false
	}
	m := max(math.Abs(float64(v[0])), math.Abs(float64(v[1])), math.Abs(float64(v[2])), math.Abs(float64(v[3])))
	if m == 0 {
		return Vec4[T]{}, false
	}
	x, y, z, w := float64(v[0])/m, float64(v[1])/m, float64(v[2])/m, float64(v[3])/m
	n := math.Hypot(math.Hypot(x, y), math.Hypot(z, w))
	return V4(T(x/n), T(y/n), T(z/n), T(w/n)), true
}
func (v Vec4[T]) XYZ() Vec3[T] { return V3(v[0], v[1], v[2]) }

// Project divides homogeneous coordinates by W, rejecting points at infinity.
func (v Vec4[T]) Project() (Vec3[T], bool) {
	if !v.Finite() || v[3] == 0 {
		return Vec3[T]{}, false
	}
	p := V3(v[0]/v[3], v[1]/v[3], v[2]/v[3])
	return p, p.Finite()
}
