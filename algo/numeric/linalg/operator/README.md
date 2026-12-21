# Host linear operators

This package defines the minimal square linear mapping used by the Krylov
solvers:

```go
type Operator[T Scalar] interface {
    Dimension() int
    Apply(ctx context.Context, dst, src []T) error
}
```

Apply overwrites dst with A*src. Preconditioners use the same contract to
apply M^-1. Source and destination must be disjoint, and the callback may
not mutate or retain either slice beyond the call. A fixed linear mapping
is required for the duration of a solve. The operator owns no solver
workspace.

- NewDense copies a square row-major matrix.
- NewCSR borrows an immutable ds/matrix/sparse/csr.Matrix.
- NewCSC converts canonical CSC values into owned CSR once.
- NewFunc wraps a dimension-specific matrix-free callback (e.g. stencil).

Dense and CSR operators are safe to share across independent solves. A
custom callback is responsible for its own thread safety. The built-in
operations validate dimensions and finite values and observe cancellation.
Numerical kernels resident on a compute execution use the separate
[accelerated operator interface](../iterative/accelerated/README.md).
