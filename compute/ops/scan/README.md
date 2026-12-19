# Prefix scans

Scan computes cumulative aggregation over logical vector order. Supported
scalar types are Float32, Float64, Complex64, Complex128, Int32, Int64,
Uint32 and Uint64. Sum and Product support every type; Min and Max
support ordered real and integer types only.

| Kind | Exclusive identity |
| --- | --- |
| Sum | Zero |
| Product | One |
| Min | Positive infinity or largest representable integer |
| Max | Negative infinity or smallest representable integer |

Inclusive includes the current value; Exclusive writes only the reduction
of preceding values in the same segment. Segmented takes an int32 flag
vector: the first element always starts a segment, and every nonzero
flag starts another segment before its corresponding element. Empty
scans are no-ops. Floating min/max propagate NaN and integers wrap at
their bit width.

```go
ops := scan.Float64()
err := ops.PrefixAsync(ctx, stream, dst, src,
    scan.Options{Kind: scan.Sum, Mode: scan.Inclusive})
err = ops.SegmentedAsync(ctx, stream, dst, src, heads,
    scan.Options{Kind: scan.Max, Mode: scan.Exclusive})
```

For src = [3, 1, 4, 2], inclusive sum is [3, 4, 8, 10]; exclusive
sum is [0, 3, 4, 8]. With heads = [0, 0, 1, 0], segmented
inclusive sum is [3, 4, 4, 6].

Same-device signed-stride views are required. Exact source/destination
alias is supported, partial alias is rejected, and segment flags must
not overlap output. No extra caller workspace is required.

CPU uses a sequential scan; the CUDA implementation uses a cooperative
256-thread block with tiled segmented prefix propagation. It is not a
full multi-block scalable scan; floating-point roundoff can differ from
sequential order. The CUDA path uses numerical PTX (CUDA 12.9+, SM 5.0+).
