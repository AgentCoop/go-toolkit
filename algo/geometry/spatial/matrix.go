package spatial

import "math"

// Mat2, Mat3 and Mat4 store columns consecutively in memory: index = c*N+r.
// All operations return independent values. The zero value is a zero matrix.
type Mat2[T Float] [4]T
type Mat3[T Float] [9]T
type Mat4[T Float] [16]T

func Identity2[T Float]() Mat2[T] { return Mat2[T]{1, 0, 0, 1} }
func Identity3[T Float]() Mat3[T] { return Mat3[T]{1, 0, 0, 0, 1, 0, 0, 0, 1} }
func Identity4[T Float]() Mat4[T] { return Mat4[T]{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1} }

func matrixIndex(n, r, c int) int {
	if r < 0 || r >= n || c < 0 || c >= n {
		panic("spatial: matrix index out of bounds")
	}
	return c*n + r
}

// Mat2FromRows, Mat3FromRows and Mat4FromRows accept row vectors and convert to column-major storage.
func Mat2FromRows[T Float](a, b Vec2[T]) Mat2[T] { return Mat2[T]{a[0], b[0], a[1], b[1]} }
func Mat3FromRows[T Float](a, b, c Vec3[T]) Mat3[T] {
	return Mat3[T]{a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2]}
}
func Mat4FromRows[T Float](a, b, c, d Vec4[T]) Mat4[T] {
	return Mat4[T]{a[0], b[0], c[0], d[0], a[1], b[1], c[1], d[1], a[2], b[2], c[2], d[2], a[3], b[3], c[3], d[3]}
}

func (m Mat2[T]) At(r, c int) T      { return m[matrixIndex(2, r, c)] }
func (m Mat3[T]) At(r, c int) T      { return m[matrixIndex(3, r, c)] }
func (m Mat4[T]) At(r, c int) T      { return m[matrixIndex(4, r, c)] }
func (m *Mat2[T]) Set(r, c int, v T) { m[matrixIndex(2, r, c)] = v }
func (m *Mat3[T]) Set(r, c int, v T) { m[matrixIndex(3, r, c)] = v }
func (m *Mat4[T]) Set(r, c int, v T) { m[matrixIndex(4, r, c)] = v }

func add[T Float](dst, a, b []T) {
	for i := range dst {
		dst[i] = a[i] + b[i]
	}
}
func sub[T Float](dst, a, b []T) {
	for i := range dst {
		dst[i] = a[i] - b[i]
	}
}
func scale[T Float](dst, a []T, v T) {
	for i := range dst {
		dst[i] = a[i] * v
	}
}
func mul[T Float](dst, a, b []T, n int) {
	for c := 0; c < n; c++ {
		for r := 0; r < n; r++ {
			var v T
			for k := 0; k < n; k++ {
				v += a[k*n+r] * b[c*n+k]
			}
			dst[c*n+r] = v
		}
	}
}
func mulVec[T Float](dst, a, b []T, n int) {
	for r := 0; r < n; r++ {
		var v T
		for k := 0; k < n; k++ {
			v += a[k*n+r] * b[k]
		}
		dst[r] = v
	}
}
func transpose[T Float](dst, a []T, n int) {
	for c := 0; c < n; c++ {
		for r := 0; r < n; r++ {
			dst[c*n+r] = a[r*n+c]
		}
	}
}
func finiteMatrix[T Float](a []T) bool {
	for _, v := range a {
		if !IsFinite(v) {
			return false
		}
	}
	return true
}

func (m Mat2[T]) Add(n Mat2[T]) (r Mat2[T])    { add(r[:], m[:], n[:]); return }
func (m Mat3[T]) Add(n Mat3[T]) (r Mat3[T])    { add(r[:], m[:], n[:]); return }
func (m Mat4[T]) Add(n Mat4[T]) (r Mat4[T])    { add(r[:], m[:], n[:]); return }
func (m Mat2[T]) Sub(n Mat2[T]) (r Mat2[T])    { sub(r[:], m[:], n[:]); return }
func (m Mat3[T]) Sub(n Mat3[T]) (r Mat3[T])    { sub(r[:], m[:], n[:]); return }
func (m Mat4[T]) Sub(n Mat4[T]) (r Mat4[T])    { sub(r[:], m[:], n[:]); return }
func (m Mat2[T]) Scale(v T) (r Mat2[T])        { scale(r[:], m[:], v); return }
func (m Mat3[T]) Scale(v T) (r Mat3[T])        { scale(r[:], m[:], v); return }
func (m Mat4[T]) Scale(v T) (r Mat4[T])        { scale(r[:], m[:], v); return }
func (m Mat2[T]) Mul(n Mat2[T]) (r Mat2[T])    { mul(r[:], m[:], n[:], 2); return }
func (m Mat3[T]) Mul(n Mat3[T]) (r Mat3[T])    { mul(r[:], m[:], n[:], 3); return }
func (m Mat4[T]) Mul(n Mat4[T]) (r Mat4[T])    { mul(r[:], m[:], n[:], 4); return }
func (m Mat2[T]) MulVec(v Vec2[T]) (r Vec2[T]) { mulVec(r[:], m[:], v[:], 2); return }
func (m Mat3[T]) MulVec(v Vec3[T]) (r Vec3[T]) { mulVec(r[:], m[:], v[:], 3); return }
func (m Mat4[T]) MulVec(v Vec4[T]) (r Vec4[T]) { mulVec(r[:], m[:], v[:], 4); return }
func (m Mat2[T]) Transpose() (r Mat2[T])       { transpose(r[:], m[:], 2); return }
func (m Mat3[T]) Transpose() (r Mat3[T])       { transpose(r[:], m[:], 3); return }
func (m Mat4[T]) Transpose() (r Mat4[T])       { transpose(r[:], m[:], 4); return }
func (m Mat2[T]) Finite() bool                 { return finiteMatrix(m[:]) }
func (m Mat3[T]) Finite() bool                 { return finiteMatrix(m[:]) }
func (m Mat4[T]) Finite() bool                 { return finiteMatrix(m[:]) }

// eliminate uses partial pivoting on a fixed-size stack workspace. Arithmetic
// is performed in float64 even for float32 inputs. Returns false on an exact
// zero pivot or nonfinite intermediate; it is not a condition-number estimator.
func eliminate[T Float](a []T, n int, dst []T) (float64, bool) {
	if !finiteMatrix(a) {
		return math.NaN(), false
	}
	var work [4][8]float64
	for r := 0; r < n; r++ {
		for c := 0; c < n; c++ {
			work[r][c] = float64(a[c*n+r])
		}
		work[r][n+r] = 1
	}
	det := float64(1)
	for k := 0; k < n; k++ {
		p := k
		for r := k + 1; r < n; r++ {
			if math.Abs(work[r][k]) > math.Abs(work[p][k]) {
				p = r
			}
		}
		if work[p][k] == 0 {
			return 0, false
		}
		if p != k {
			work[p], work[k] = work[k], work[p]
			det = -det
		}
		pivot := work[k][k]
		det *= pivot
		if dst == nil {
			for r := k + 1; r < n; r++ {
				f := work[r][k] / pivot
				for c := k + 1; c < n; c++ {
					work[r][c] -= f * work[k][c]
					if !IsFinite(work[r][c]) {
						return math.NaN(), false
					}
				}
			}
		} else {
			for c := k; c < 2*n; c++ {
				work[k][c] /= pivot
				if !IsFinite(work[k][c]) {
					return det, false
				}
			}
			for r := 0; r < n; r++ {
				if r != k {
					f := work[r][k]
					if f == 0 {
						continue
					}
					for c := k; c < 2*n; c++ {
						work[r][c] -= f * work[k][c]
						if !IsFinite(work[r][c]) {
							return det, false
						}
					}
				}
			}
		}
	}
	if dst != nil {
		for r := 0; r < n; r++ {
			for c := 0; c < n; c++ {
				v := T(work[r][n+c])
				if !IsFinite(v) {
					return det, false
				}
				dst[c*n+r] = v
			}
		}
	}
	return det, true
}
func (m Mat2[T]) Determinant() T { d, _ := eliminate(m[:], 2, nil); return T(d) }
func (m Mat3[T]) Determinant() T { d, _ := eliminate(m[:], 3, nil); return T(d) }
func (m Mat4[T]) Determinant() T { d, _ := eliminate(m[:], 4, nil); return T(d) }

// Inverse rejects singular matrices and nonrepresentable inverses.
func (m Mat2[T]) Inverse() (Mat2[T], bool) {
	var r Mat2[T]
	_, ok := eliminate(m[:], 2, r[:])
	if !ok {
		return Mat2[T]{}, false
	}
	return r, true
}
func (m Mat3[T]) Inverse() (Mat3[T], bool) {
	var r Mat3[T]
	_, ok := eliminate(m[:], 3, r[:])
	if !ok {
		return Mat3[T]{}, false
	}
	return r, true
}
func (m Mat4[T]) Inverse() (Mat4[T], bool) {
	var r Mat4[T]
	_, ok := eliminate(m[:], 4, r[:])
	if !ok {
		return Mat4[T]{}, false
	}
	return r, true
}
func (m Mat4[T]) Linear() Mat3[T] {
	return Mat3[T]{m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]}
}
func (m Mat3[T]) Mat4() Mat4[T] {
	return Mat4[T]{m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0, 0, 0, 0, 1}
}
func (m Mat4[T]) TransformPoint(v Vec3[T]) (Vec3[T], bool) { return m.MulVec(v.Vec4(1)).Project() }
func (m Mat4[T]) TransformDirection(v Vec3[T]) Vec3[T]     { return m.MulVec(v.Vec4(0)).XYZ() }

// NormalMatrix is the inverse transpose of the linear transform.
func (m Mat4[T]) NormalMatrix() (Mat3[T], bool) {
	n, ok := m.Linear().Inverse()
	return n.Transpose(), ok
}
