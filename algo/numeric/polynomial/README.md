# Polynomial algebra

An immutable generic polynomial over native float64 or complex128. Coefficients
are in **ascending** monomial order, with exact trailing zeros removed. The zero
polynomial has degree -1. New and Coefficients copy their inputs/results.

```go
p, err := polynomial.New([]float64{-2, 0, 1}) // x² - 2
if err != nil {
    return err
}
v, d := p.EvalDerivative(2) // value 2, derivative 4
r, err := p.Roots(ctx, polynomial.RootOptions{})
// r.Roots contains two complex values near ±sqrt(2).
```

Operations: Horner evaluation and simultaneous derivative, derivative and
antiderivative, definite integral, addition/subtraction, scaling,
multiplication, long division with remainder and construction from roots.
Evaluation is O(n), direct multiplication O(nm). Operations do not silently
trim small nonzero coefficients.

Roots handles exact zero roots structurally, solves degrees one and two by
closed forms, and uses variable-scaled simultaneous Aberth–Ehrlich iteration
at higher degrees. Results include all complex candidates, maximum normalized
backward residual and convergence status. The degree and iteration limits
prevent unbounded iteration; per iteration cost is O(n²). Repeated roots and
widely separated root magnitudes can be ill-conditioned; backward convergence
does not guarantee forward accuracy, distinct roots, or multiplicity.
Unrepresentable intermediate values are rejected. This is not a symbolic
algebra system or arbitrary-precision root certification.
