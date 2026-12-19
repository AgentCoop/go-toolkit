# Vector operations

Typed synchronous and stream-based asynchronous numerical vector operators. Definitions and validation live
here; portable-Cpu implementations live in compute/backend/cpu. No native
libraries, implicit backend registration, data copies, device transfers,
goroutines or fallback after an invoked kernel fails.

## Operation sets

Float32(), Float64(), Complex64() and Complex128() return the stable typed
operation sets for built-in floating/complex scalar types. Each set has
public operation tokens (AXPYOp, ScaleOp, CopyOp, DotOp, DotConjOp, Norm1Op,
Norm2Op, NormInfOp) for custom backend registration. Copying an operation
set preserves token identity; providers must use these tokens rather than
define duplicate names. Named Go scalar types and integers are not registered
by the standard sets.

| Operation | Contract |
|---|---|
| AXPY(ctx, exec, y, x, alpha) | y[i] += alpha*x[i] |
| Scale(ctx, exec, x, alpha) | x[i] *= alpha |
| Copy(ctx, exec, dst, src) | dst[i] = src[i] |
| Dot(ctx, exec, x, y) | sum(x[i]*y[i]), no conjugation |
| DotConj(ctx, exec, x, y) | sum(conj(x[i])*y[i]), identical to Dot for real data |
| Norm1(ctx, exec, x) | sum(abs(x[i])) |
| Norm2(ctx, exec, x) | sqrt(sum(abs(x[i])^2)) |
| NormInf(ctx, exec, x) | max(abs(x[i])) |

Convenience float64 functions: AXPY64, Scale64, Copy64, Dot64, Norm64 (L2).
Dot returns the scalar type. All norms return float64, including for
float32/complex64 inputs. Complex abs is Euclidean magnitude; Norm1 is
not the BLAS complex ASUM convention of summing |real|+|imag|.

## Classical BLAS Level 1 coverage

| Routine family | API | Dtypes |
|---|---|---|
| COPY, SWAP, SCAL, AXPY | Copy, Swap, Scale (also COPY, SWAP, SCAL), AXPY | FP32/64, C64/128 |
| CSSCAL, ZDSCAL | ScaleReal | C64/128 (also available for real) |
| DOT, DOTU, DOTC | Dot, DotConj (also DOT, DOTU, DOTC) | FP32/64, C64/128 |
| DSDOT, SDSDOT | DSDOT, SDSDOT | FP32 input, FP64 accumulation |
| NRM2, ASUM, IAMAX | Norm2 (also NRM2), ASUM, IAMAX | FP32/64, C64/128 |
| ROT, ROTG | ROT, ROTG / ROTGInto | FP32/64, C64/128 |
| ROTM, ROTMG | ROTM, ROTMG / ROTMGInto | FP32/64 |

All device operations have stream variants. Package-level ROTG and ROTMG
are host scalar helpers; the resident variants also work on CUDA.
IAMAX returns a zero-based index (ErrEmptyReduction for empty input). The API is typed Go,
not the Fortran or C BLAS ABI.

### Resident Givens rotations

`ROTGInto(ctx, exec, p, ab)` writes `[c,s,r,z]` from a two-element view
`[a,b]`; the input is unchanged, complex c is real and complex z is zero.
`ROTFrom(ctx, exec, x, y, p)` consumes these coefficients on the same device.
For real types, `ROTMGInto` maps `[d1,d2,x1,y1]` into
`[d1',d2',x1',h11,h12,h21,h22]`; `ROTMFrom` applies the expanded matrix.
Both operations support signed strides and require disjoint writable views.
Modified generation rejects nonfinite inputs or unrepresentable outputs,
leaving the destination unchanged. Async errors surface on stream completion;
queued dependent operations are not automatically cancelled.

```go
err := ops.ROTGIntoAsync(ctx, stream, params, ab)
// Check err before submitting the dependent rotation.
err = ops.ROTFromAsync(ctx, stream, x, y, params)
```

The coefficients remain resident; no host read of numerical operands is
needed. CUDA modified generation uses a small checked status value.

## Usage

```go
rt, err := compute.New(ctx,
    compute.Options{}.WithBackend(cpu.New()),
    compute.Options{}.WithKernels(cpu.Kernels()),
)
// Handle err, then defer rt.Close().
dev, err := rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"})
exec, err := rt.Execution(dev)
x, err := view.NewVector(dev, []float64{1,2,3})
y, err := view.NewVector(dev, []float64{10,20,30})
err = vector.AXPY64(ctx, exec, y, x, 2)
dot, err := vector.Dot64(ctx, exec, x, y) // 168
```

Check errors before using returned values. See the runnable example_test.go.
All calls require a registered compatible kernel, including empty inputs;
an empty supported reduction returns zero and an empty write is a no-op.
The wrapper validates the exact live opened device of all views, equal
lengths for binary operations, and aliasing before touching output.
Internally overlapping output (e.g. zero stride with more than one element)
is rejected. Exact aliasing is safe for AXPY/Copy; possible partial overlaps
are conservatively rejected even if the underlying strided elements are
actually disjoint. Read-only reductions accept shared and broadcast inputs.

## Numerical behavior

Portable kernels iterate in logical index order and exploit contiguous
slices where appropriate; the same kernel supports arbitrary signed strides.
Eligible contiguous real AXPY/Scale kernels select AVX2 or AVX-512F;
other kernels use portable Go. Large reductions use parallel partials. Dot uses
accumulation in the input scalar type; it is not compensated and
can overflow or lose precision when terms cancel. Norm2 uses a scaled
sum-of-squares accumulator, with separate real/imaginary components for
complex values, to avoid premature overflow/underflow from squaring. Norm1
uses float64 accumulation; NormInf uses magnitudes. All norms
propagate NaN even if an infinity is present; otherwise infinity produces
positive infinity. AXPY/Scale use ordinary Go floating-point arithmetic,
including zero coefficients (no zero-times-Inf shortcut). Fixed partition and merge
order is deterministic for a fixed worker policy, not a
promise of bitwise identity across hardware or compilers.

The CPU implementation polls context cancellation between chunks of up to
4096 elements. Completed chunks may remain changed when cancellation is
observed. Failed reductions return their zero result and an error. On a
kernel error or panic the wrapper never redispatches to try another kernel.
Independent calls may overlap; operand mutation/alias races are the
caller's responsibility.

## Extension

cpu.Kernels() is a separate backend.KernelProvider registered explicitly
alongside cpu.New(). It registers typed portable operations for four scalar types and eligible
higher-priority SIMD candidates for real AXPY and Scale. A provider may add compatible higher-priority implementations
with shape, stride, dtype, device and capability predicates. Deterministic execution can be requested through ExecutionOptions.
Integer arithmetic is not registered by the built-in sets.

## CUDA

The NVIDIA CUDA backend registers all eight real operations for float32 and
float64 on CUDA GPUs with compute capability 5.0 or newer. It accepts owned
device vector views, signed element strides and waits for GPU completion.
Dot/DotConj use the same real reduction kernel; norms return float64, including
FP32 inputs. Norm2 uses a scaled two-pass reduction to avoid intermediate
overflow/underflow. GPU reductions use a fixed tree, so rounding may differ
from the CPU reduction order. All classical BLAS Level 1 families are available for their applicable real
and complex dtypes with the numerical PTX module (CUDA Driver API 12.9+, SM 5.0+).
Complex Fill, AXPBY, Add/Sub/Mul/Div, resident scalar updates and Sum also
use that module. The CPU implementation supports real and complex kernels.
See ../../backend/cuda/README.md.


## Asynchronous operations

The same typed operation sets expose AXPYAsync, ScaleAsync, CopyAsync,
DotAsync, DotConjAsync, Norm1Async, Norm2Async, NormInfAsync and
ScaleByScalarAsync. The reduction output is a one-element view resident on
the selected device; norm outputs are float64 even for FP32 inputs. Dedicated
async tokens must be registered by stream-aware kernel providers. See
[stream contracts](../../stream/README.md) for ordering and lifecycle.

## Extended operations

Fill, AXPBY, Add, Sub, Mul, Div, Swap, Sum and AXPYByScalarAsync
are also registered. Add/Sub/Mul/Div update the destination in place
(`y = y op x`). AXPBY computes `y = alpha*x + beta*y`. Min, Max,
ArgMin and ArgMax are real-only synchronous reductions; NaN takes
precedence and ties choose the earliest logical index. PrepareAXPY and
PrepareScale bind live views and selected kernels for reuse; coefficients
remain per-call arguments.


## Indexed operations and normalization

`Gather(ctx, exec, dst, src, indices)` reads
`dst[i] = src[indices[i]]`; `Scatter` assigns `dst[indices[i]] = src[i]`.
Indices are resident int32 vectors. Both operations check all indices before
writing; duplicate scatter destinations are resolved in input order (last
wins). Output/input and output/index overlap are rejected. These checked
operators are synchronous.

`Normalize` and `NormalizeAsync` scale a vector in place to unit Euclidean
norm, using scaled accumulation and division to avoid overflowing the norm
itself for finite inputs. Zero vectors are unchanged. NaN propagates and
infinite entries follow division by infinity. CPU supports real and complex;
CUDA real kernels require the numerical PTX module; complex Gather, Scatter
and Normalize are not yet registered.

### Validated linear combinations

LinearCombinationCheckedAsync combines up to MaxCombinationTerms weighted vectors
and clears a resident int64 predicate if any output is nonfinite. Initialize
that predicate to one before submission, and observe it only after stream
completion. The predicate is sticky across operations; successful combinations
never overwrite a previously cleared flag. Zero coefficients still skip their
inputs, exact data aliases are permitted and partial overlap is rejected. The
predicate may not alias any data operand. CPU uses specialized contiguous loops
and cache-local validation; CUDA validates in the arithmetic kernel and clears
the flag with an atomic update per failing block.
