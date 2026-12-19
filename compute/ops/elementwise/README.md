# Element-wise numerical operations

The package exposes synchronous and asynchronous typed operations on
same-device vectors with arbitrary signed strides. CPU and CUDA support
the same new operation families; CUDA uses the numerical PTX module
(CUDA 12.9+, SM 5.0+).

## Operation sets

| Constructor | Supported operations |
| --- | --- |
| Float32, Float64 | All real math, arithmetic, components, predicates, comparisons, selection |
| Complex64, Complex128 | Arithmetic, conjugation, complex components, equality, predicates, selection |
| Mask | Boolean logic on int32 masks |

- Out-of-place arithmetic: Add, Sub, Mul, Div, Neg, Square, Conj, Reciprocal.
- Existing real scalar transforms: Abs, Sqrt, Exp, Log, Pow (scalar
  exponent), Reciprocal, Clamp.
- Roots, powers and logarithms: Cbrt, Rsqrt, Exp2, Expm1, Log2, Log10,
  Log1p, PowVector.
- Trigonometric: Sin, Cos, Tan, Asin, Acos, Atan, Atan2.
- Hyperbolic: Sinh, Cosh, Tanh, Asinh, Acosh, Atanh.
- Rounding and sign: Floor, Ceil, Trunc, Round (ties away from zero),
  RoundEven (ties to even), Sign, CopySign.
- Special functions: Erf, Erfc, Gamma, Hypot.
- Activations: ReLU, Sigmoid, Softplus, SiLU.
- Real binary functions: Minimum, Maximum, Mod (truncated remainder),
  Remainder (nearest-multiple remainder), Hypot, Atan2, PowVector, CopySign.
- Components: Magnitude, Real, Imag, Phase (float64 destinations).
- Predicates: IsNaN, IsInf, IsFinite, NonZero, Equal, NotEqual, real Less,
  LessEqual, Greater and GreaterEqual.
- Where selects the first or second value source by a resident mask.
  Mask().And, Or, Xor and Not combine masks.

For complex inputs, a predicate evaluates both scalar components.
A complex value is nonzero if either component is nonzero. Components
return float64 and permit no cross-dtype storage overlap. Predicates
write int32 (canonical zero or one); Where and mask logic accept every
nonzero mask element as true.

Exact in-place aliasing is permitted for same-dtype value operations,
and output may alias either value input exactly. Internally overlapping
outputs and partial overlap are rejected. All arrays must belong to the
same opened device. Mathematical exception behavior follows native
floating-point operations; no implicit clamping or error is applied to
invalid domains. Minimum/Maximum propagate NaN. Real transcendental
functions are evaluated in float64 before conversion; exact cross-backend
bitwise reproducibility is not promised, especially at exceptional values.

```go
ops := elementwise.Float32()
err := ops.SinAsync(ctx, stream, dst, src)
err = ops.LessAsync(ctx, stream, mask, dst, limit)
err = ops.WhereAsync(ctx, stream, dst, mask, dst, limit)
```

These are vector-level primitives, not a broadcasting tensor API. General
complex transcendental functions and arbitrary integer/bitwise arithmetic
are not implemented here. Existing vector in-place operations stay
available with their original signatures and dispatch tokens.
