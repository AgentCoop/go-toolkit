# Matrix equilibration

`EquilibrateDense` and `EquilibrateSparse` return immutable positive
real diagonal scaling factors. Dense storage is row-major; sparse storage
is canonical CSC. Both support real and complex double precision.
Rectangular matrices are supported for scaling itself.

- `MaxNorm`: normalize nonzero rows then columns by maximum magnitude.
- `Ruiz`: repeat simultaneous inverse-square-root row and column scaling
  with a configurable sweep limit and tolerance.
- Structurally/numerically zero rows and columns retain their scale of one
  and are reported in the statistics; equilibrium of nonzero norms is
  reported separately.

Apply A' = Dr A Dc via `ApplyDense` or `ApplySparse`. For a normal solve,
b' = Dr b and x = Dc y. For transpose or conjugate-transpose, exchange the
row and column factors. `WrapFactor` performs these transformations on
every solve, including those from condition estimation and refinement. The
wrapped factor must have been computed from the scaled matrix.

Conversion uses exponent-aware multiplication to reduce intermediate
overflow/underflow; it cannot represent an intrinsically unrepresentable
floating-point result. Nonfinite results return an error. Scaling cannot
guarantee nonsingularity or acceptable conditioning.
