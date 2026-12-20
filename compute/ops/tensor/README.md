# Tensor primitives

Typed Float32 and Float64 operations over contiguous resident vectors.
Use `tensor.Float32()` or `tensor.Float64()` with the selected execution or
stream; synchronous and asynchronous variants share validation. No numerical
operand transfers or device fallback occur inside the operation.

| Operation | Mathematical behavior |
| --- | --- |
| Map | Gather by int32 indices; any index outside the source domain returns zero |
| MapAdjoint | Add an ordered CSR-style sum into each destination element; deterministic repeated-index accumulation |
| Rows | LogSoftmax, LayerNorm, RMSNorm or Max over equal-length rows |
| RowsBackward | Vector-Jacobian product of the selected row operation |
| DropoutMask | Explicitly seeded inverted Bernoulli mask |

`MapAdjoint` clamps offsets to the indices length, treats reversed ranges as
empty and ignores invalid indices. An actual transpose of Map requires
constructing its correct reverse adjacency; the autodiff tape builds and
caches that plan. Destination and input storage must be disjoint; all views
must belong to the same opened compute device and remain live until the work
completes.

`Rows` uses max-shifted log-sum-exp, population variance (or mean square for
RMSNorm), and first-index ties for Max. Backward accepts saved log-probabilities
for LogSoftmax, original inputs for other modes. Row results are contiguous;
only Max reduces the output width to one. Epsilon must be positive and finite
for normalization. Row statistics accumulate in double precision for both
types. CPU partitions independent rows based on total element count; CUDA
uses a single thread for short rows and 256-thread cooperative shared-memory
reductions for widths of at least 64 with deterministic merge order.

```go
// x, y and g are same-device contiguous view.Vector[float32] values.
ops := tensor.Float32()
err := ops.RowsAsync(ctx, stream, y, x, features, tensor.LogSoftmax, 0)
if err != nil { return err }
err = ops.RowsBackwardAsync(ctx, stream, dx, y, g, features, tensor.LogSoftmax, 0)
if err != nil { return err }
return stream.Synchronize(ctx)
```

All CUDA entries use the existing numerical PTX 8.8 module (driver API
12.9+, SM 5.0+). These are reference kernels, not Tensor Core, FlashAttention
or specialized spatial convolution implementations. Convolution and pooling
are composed in the neural-network layer from indexed patch transforms,
GEMM and row reductions.
