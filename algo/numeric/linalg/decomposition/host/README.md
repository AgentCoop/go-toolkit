# Native pivoted QR

FactorQR builds an immutable column-pivoted Householder factorization A*P=Q*R
of a real or complex row-major rectangular matrix. It needs no compute
execution, CUDA driver, or external LAPACK library. The source matrix and
RHS are unmodified; callers can reuse a factor across RHS and goroutines.

```go
q, err := host.FactorQR(ctx, m, n, a, 0)
if err != nil {
    return err
}
x, err := q.Solve(ctx, b)
rank := q.Rank()
```

Column norms are recomputed while selecting pivots for robustness. Rank is
estimated by comparing leading R diagonals with RCond times the largest
initial pivot; a zero RCond selects machine epsilon times max(m,n).
For a rank-deficient or underdetermined matrix, a second QR of the conjugate
transpose of the leading R block produces the minimum-norm solution of
the truncated system. That second factorization is currently rebuilt per
Solve call. Rank estimation is not a substitute for an SVD when singular
values cluster near the threshold.

Factorization costs O(m n min(m,n)) arithmetic, O(mn) storage. Full-column-rank
solves cost O(mn+n²); deficient/underdetermined solves also factor an n-by-r
block, r being the estimated rank.

## Cholesky (real SPD)

`FactorCholesky(ctx, n, a)` factors a finite symmetric row-major real matrix
into an immutable lower triangular factor. The input is not modified.
`Lower` returns a copy, `LogDet` is the natural log determinant, `Whiten`
solves the lower-triangular system using caller-supplied scratch, and
`Solve` solves the original SPD system. Non-positive pivots and asymmetric
inputs return `ErrNotPositiveDefinite`. Regularization, if needed, is a caller
decision. Factorization costs O(n³) and solves cost O(n²).
