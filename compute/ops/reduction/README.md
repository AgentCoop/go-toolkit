# Reductions

All new methods write resident results and provide Sync and Async forms.
The Float32, Float64, Complex64 and Complex128 constructors expose these
methods alongside DotPair, DotBatch and Norm2Batch.

| Methods | Destination | Empty input |
| --- | --- | --- |
| Sum, Product | One T | Zero, one respectively |
| Mean | One T | ErrEmpty |
| Variance, StdDev | One float64 | ErrDegreesOfFreedom |
| RMS | One float64 | ErrEmpty |
| SumSquares | One float64 | Zero |
| LogSumExp (real only) | One float64 | Negative infinity |
| CountNonZero, All, Any | One int64 | Zero, one, zero |
| Min, Max (real only) | One T and one int64 index | ErrEmpty |

Variance and StdDev take ddof with 0 <= ddof < n, divide the centered
squared deviation sum by n-ddof, and return a real result. For complex
input the deviation is the squared complex magnitude. RMS is the square
root of the mean squared magnitude. SumSquares and RMS use scaled
accumulation to reduce overflow/underflow; an unrepresentable result may
still overflow. LogSumExp uses max-shifting for numerical stability.
The current reference variance implementation uses Welford updates.

Min/Max return the first logical index in a tie; the first NaN propagates.
Complex values have no implicit ordering. Counts treat nonzero as true
(including NaN). All and Any produce int64 0 or 1. Means, products and
sums have the input scalar dtype.

Outputs must be disjoint from inputs and each other; strides may be
signed. No numerical operands are transferred by the implementation.
The new CUDA sum/product/mean/count and DotPair kernels use a cooperative
block; statistics and extrema currently use serial reference kernels.
Floating-point reduction results can differ across backends due to
operation ordering. Whole-vector reductions are provided; arbitrary
tensor axes, keyed/grouped reductions, histograms and quantiles remain
separate future work.

```go
ops := reduction.Float64()
err := ops.VarianceAsync(ctx, stream, variance, x, 1)
err = ops.MaxAsync(ctx, stream, maximum, index, x)
```

The existing BLAS-oriented Dot, DotConj, norms, and host-returning extrema
remain in vector. DotPair supports real and complex values on both
backends and computes two unconjugated dot products.
