# Approximation and fitting

Native host fitting algorithms. Linear least squares supports real float64
and complex128, optional nonnegative observation weights and ridge
regularization. Matrix inputs are row-major and are not modified.

```go
r, err := approximation.LeastSquares(ctx, 3, 2,
    []float64{1, 0, 1, 1, 1, 2},
    []float64{1, 3, 5},
    approximation.Options{})
// r.Coefficients is approximately [1, 2].
```

The objective is sum_i w_i |A_i x - b_i|² + ridge ||x||². The solver uses
[column-pivoted Householder QR](../linalg/decomposition/host) on the weighted,
optionally augmented design. It does not form normal equations. Rank is an
estimate based on pivoted R's leading diagonals and RCond, not an SVD
singular-value rank. For rank deficiency the solver returns a minimum-norm
solution of the rank-truncated system; RequireFullRank turns rank deficiency
into an error. Ridge regularizes every coefficient, including an intercept,
and Rank is measured on the augmented design.

Polynomial approximation uses a scaled Chebyshev basis with Clenshaw
evaluation, avoiding large powers of unscaled abscissae.

```go
model, err := approximation.FitPolynomial(ctx,
    []float64{1e9 - 2, 1e9 - 1, 1e9, 1e9 + 1, 1e9 + 2},
    []float64{-5, 0, 3, 4, 3}, 2, approximation.Options{})
if err != nil {
    return err
}
fmt.Println(model.Eval(1e9 + 0.5)) // 3.75
```

Coefficients belong to the Chebyshev basis in t=(x-Center)/Scale, **not** to
the unscaled monomial basis. Polynomial extrapolation can be ill-conditioned.
Least-squares residuals are measured on the original samples, with separate
weighted and unweighted norms; the penalty is not included in either.
For a fixed matrix and multiple RHS, use host.FactorQR directly. For nonlinear
least squares, see [nonlinear](../nonlinear).
