# Streams and events

Streams are independent ordered queues bound to an exact opened device. The
root compute package owns Stream, created by Execution.NewStream; this
package defines Factory, Stream, TransferStream, Event and stream-specific
errors without importing compute. One Event interface is used by provider
markers and runtime ownership wrappers; there is no duplicate native event
contract. CPU queue scheduling and completion are in backend/cpu; CUDA native
submission and completion are in backend/cuda. Every device must explicitly
implement stream.Factory; the runtime does not construct fallback queues.

## Submission and completion

```go
s, err := exec.NewStream(ctx)
// Check err and arrange to close s.
err = vector.Float64().AXPYAsync(ctx, s, y, x, 2)
err = vector.Float64().ScaleAsync(ctx, s, y, 0.5)
err = s.Synchronize(ctx)
```

Check every error. Submission only means work was accepted, not completed.
CPU streams run ordered tasks on one bounded queue worker; large vector kernels still
use their existing parallel worker policy. CUDA streams enqueue directly in
the driver on nonblocking native streams. There is no implicit CPU fallback,
global current stream, or per-operation goroutine.

Record inserts a one-shot marker. Wait observes host completion; Ready queries
without waiting; WaitEvent inserts a dependency in another stream on the same
exact opened device. Previously submitted dependencies remain valid after
closing their event. Independently queued conflicting reads/writes must be
ordered explicitly. Synchronous calls do not automatically depend on a stream.

Context cancellation prevents admission or interrupts a completion wait;
it does not cancel already accepted work. Software stream failures are sticky:
later tasks are skipped and completion markers report the first failure.
Native submission failures are returned immediately; deferred driver errors
surface at event queries/waits or synchronization. No automatic retries.

Close drains a stream and releases resources; Runtime.Close rejects admission,
drains and closes every surviving stream, destroys remaining events, then
closes devices. Individual device closure drains that device only. Do not recursively submit, wait or close the stream from its own callback,
or call Runtime.Close from a callback.
Trusted native callbacks must respect KernelContext.NativeStream; public
operators use separate async dispatch tokens so sync-only custom kernels are
never chosen for asynchronous work.

## Transfers and scalars

CUDA async uploads snapshot the source into native page-locked staging storage
before returning. Async downloads copy into pinned staging and publish into
the destination Go slice when Ready is true, Wait completes on a subsequent
event in that stream, or the stream synchronizes/closes successfully. A
GPU-side WaitEvent alone does not publish a host download. Do not read or
modify destination slices before host completion. Native staging is cached after DMA completion; configured pending transfer
limits may drain the stream early. CPU queue admission can wait for capacity
or context cancellation; admission cannot interrupt every backend mutex wait. Buffer.Close synchronizes native
work before releasing storage (it may wait for other streams on the device).

A one-element vector is used as a scalar view:

```go
ops := vector.Float64()
err = ops.DotAsync(ctx, s, x, y, dot)
err = ops.Norm2Async(ctx, s, x, norm)
err = ops.ScaleByScalarAsync(ctx, s, z, dot)
err = s.Synchronize(ctx)
```

Results remain resident on their device: dot products use input precision,
norms use float64. Scalar views must contain exactly one element; the scaling
scalar must be disjoint from the scaled vector. CUDA real FP32/FP64 and
portable CPU real/complex operations are supported. Each CUDA stream owns
reusable independent reduction scratch. Stable Norm2 uses max magnitude,
normalized squares and final multiplication/square root, all on the GPU.
The synchronous reduction API remains available for host scalar results.

## Verification

```sh
go test -race ./compute/...
CUDA_REQUIRE_GPU=1 CUDA_CACHE_DISABLE=1 go test -count=1 ./compute/backend/cuda
CUDA_REQUIRE_GPU=1 go test ./compute/backend/cuda -run '^$' \
  -bench '^BenchmarkCUDAStreamBatch$' -benchtime=200ms -count=3
```

The benchmark includes kernel completion and excludes initialization, JIT and
transfers. Compare ns/kernel for the same vector length and batch size.
