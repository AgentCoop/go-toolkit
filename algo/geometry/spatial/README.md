# Spatial math

Fixed-size generics for graphics, simulation, robotics, geometry and other 2D/3D applications. No dependencies outside the standard library.

- Vec2, Vec3, Vec4: vector operations, norms, normalization, interpolation, cross products and homogeneous projection.
- Mat2, Mat3, Mat4: fixed-size column-major matrices, multiplication, transpose, determinant, inverse and normal matrices.
- Quat: Hamilton multiplication, conjugate, inverse, axis-angle and Euler XYZ conversion, rotate, rotation matrix conversion and shortest-path SLERP.
- Affine TRS, right-handed look-at, perspective and orthographic projections using WebGPU/Vulkan depth [0,1].

Conventions: radians; right-handed coordinate system; active quaternion rotation; column vectors; column-major arrays. Multiplication A.Mul(B) applies B then A. Use Identity4 or IdentityQuat when identity is intended (zero values are zero). Normalize, inverse and projection return a bool; false means failure. Inverse uses partial pivoting, not a condition-number estimator. In extreme numerical regimes check finiteness and conditioning separately. Matrix data may be uploaded directly when serialized as float32 in little-endian order.

```go
q, ok := spatial.QuatAxisAngle(spatial.V3(float32(0), 1, 0), spatial.Radians(float32(45)))
if !ok { /* handle invalid axis */ }
model, ok := spatial.TRS(spatial.V3(float32(0), 0, 0), q, spatial.V3(float32(1), 1, 1))
```

This package complements rather than replaces the dynamically sized row-major storage and numerical algorithms in ds/matrix and algo/numeric/linalg.
