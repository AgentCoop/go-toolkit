# Device storage

`memory.Allocator` is an optional opened backend-device capability.
`memory.Buffer` is provider-side byte storage with synchronous transfers.
The runtime-facing API is `(*compute.Execution).Allocate(ctx, byteCount)`,
which returns a `*compute.Buffer` bound to the exact opened device. Buffer
copies by value are invalid. The provider owns its allocations and reclaims
remaining storage during device close; callers may close individual buffers
early. Empty allocations are supported.

The backend must serialize native memory release with reads, writes, kernels
and context destruction. The runtime holds a lease for allocation, transfer and
kernel invocation. Close does not retain a lease; it relies on the native
buffer's concurrency contract so it remains safe during runtime shutdown.

Borrowed host Go slices remain supported without allocation. CUDA supports
owned device buffers, bounded reusable device caches and pinned-host
transfer caches. CPU-owned native buffers and configurable alignment are not
implemented. Native buffer retirement may synchronize the context.
The optional memory manager exposes cache statistics and trimming; cache
limits do not limit total live allocations.
No implicit copies or dtype conversions are performed.
