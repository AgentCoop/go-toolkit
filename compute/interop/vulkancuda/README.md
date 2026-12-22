# Vulkan / CUDA external resources

Linux optional CUDA-driver adapter: import an exportable Vulkan opaque
file descriptor to a buffer mapped in an existing CUDA context, and
import external binary semaphores. The default untagged build returns
ErrUnavailable; no Vulkan/CUDA libraries are needed. Build with cuda
for imports, and cuda vulkan for the standalone round-trip diagnostic.

ImportBuffer duplicates the original FD (the producer retains ownership);
on successful import CUDA owns the duplicate. Supply the actual Vulkan
allocation size, offset, mapped size and whether it is dedicated. The
Vulkan allocation, CUDA context and imported resources must have
compatible device identity and lifetime. Keep the producer allocation
alive until the imports are released. For device identity match Vulkan
physical device UUID and CUDA device UUID -- ordinal order is not reliable.

ImportSemaphore accepts opaque-FD binary semaphores. Wait and Signal
enqueue operations on a CUDA stream. The producer must use correct Vulkan
queue-family release/acquire to/from VK_QUEUE_FAMILY_EXTERNAL and pair each
binary semaphore signal/wait. The caller must guarantee forward progress
before Close, which synchronizes the context. Do not retain/use a device
pointer after Close. Timeline semaphores and image imports are not yet
implemented.

## Hardware verification

```bash
TEST_VULKAN_CUDA=1 go test -tags 'cuda vulkan' -v ./compute/interop/vulkancuda
```

Requires Linux Vulkan headers/loader, the NVIDIA driver, CUDA SDK headers
at /usr/local/cuda/include, and pkg-config vulkan for the diagnostic.
RoundTrip(ordinal) creates a dedicated 4 KiB exportable allocation on the
UUID-matched Vulkan adapter and exports memory and two binary semaphores.
Vulkan fills it with one pattern and releases ownership; CUDA waits,
verifies and overwrites it, then signals; Vulkan waits, reacquires and
verifies the second pattern. Host copies exist only to validate the
patterns. Quadro P2000 passed this real two-way sharing test.

The adapter also exposes retained primary CUDA contexts, UUID comparison
and nonblocking streams with reusable completion events. Stream.Wait records
and waits on its own event, rather than synchronizing the entire context.
Buffer/Semaphore.Close still synchronize the context for safe teardown.

This generic adapter does not depend on WebGPU or NVENC. The sibling
go-render project provides the optional project-local wgpu-native producer
and connects these imports to the FFmpeg ExternalCUDAEncoder API. Its
hardware integration test renders and encodes directly from the shared
allocation.
