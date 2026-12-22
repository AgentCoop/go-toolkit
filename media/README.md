# Media pipeline

Reusable, renderer-independent video primitives. The default Go build does
not need FFmpeg or Pion. Hardware and native codec support are opt-in.

| Package | Responsibility |
|---|---|
| video/frame | Owned/borrowed CPU frames, PTS, padded RGBA/BGRA/I420/NV12 planes |
| video/convert | BT.709 limited-range YUV conversion, RGB channel swapping, bilinear scaling |
| codec/video | Codec-independent encoder, configuration, access units, factory |
| codec/video/backend/ffmpeg | Native libavcodec and libswscale; software H.264, HEVC, VP8, VP9, AV1 |
| codec/video/backend/nvenc | Select NVIDIA H.264, HEVC or AV1 hardware encoder |
| metrics | Fixed-size stage latency histograms |
| stream | Single encoder worker, latest-frame mailbox, bounded packet output, reconfiguration |
| container/ivf | Seekable IVF writer for VP8, VP9, AV1 |

The compute/ops/media package exposes contiguous uint8 video conversion and
scaling through synchronous or asynchronous compute dispatch. The CPU backend
is implemented; CUDA media kernels are not implemented.

## Native encoders

Build with CGO_ENABLED=1 and the ffmpeg tag. pkg-config must discover
libavcodec, libavutil and libswscale development libraries. The appropriate
encoder must be compiled into FFmpeg. NVENC additionally needs a compatible
NVIDIA driver and GPU. Listing a compiled-in encoder does not guarantee that
the hardware session can open. No ffmpeg executable is needed.

```bash
go test ./media/... ./compute/ops/media
go test -tags ffmpeg ./media/...
TEST_NVENC=1 go test -tags ffmpeg ./media/codec/video/backend/...
```

Frames carry monotonic relative timestamps in time.Duration; packet payloads
are owned by their receiver. Encoder calls are serialized by the caller.
Drain pending packets on ErrAgain and retry the input; at end of stream
flush and drain to io.EOF. The stream.Session worker implements that protocol
for live use. Consume Packets concurrently, including during Finish.
Submit makes a defensive copy; SubmitOwned transfers ownership.

The live mailbox drops stale *raw* frames under backpressure. Encoded
access units are never silently dropped; bounded output blocks the worker.
Reconfiguration of an unsupported native setting opens a fresh encoder,
drains and replaces the old encoder and forces a keyframe while maintaining
the stream timestamp timeline. A codec change needs a new session.
The default Encoder.Encode input path is CPU-backed. An optional CUDA
hardware-frame API now provides direct device-resident encoder input; see below.

See [WebRTC transport](../network/webrtc/README.md) for the optional nested
module that consumes encoded packets and provides data channels.


## Optional CUDA hardware input

```bash
TEST_NVENC=1 go test -tags 'ffmpeg cuda' -v ./media/codec/video/backend/ffmpeg
```

The CUDA build uses SDK headers at /usr/local/cuda/include (override/include
via CGO_CFLAGS if installed elsewhere) and the NVIDIA driver libcuda.
nvenc.OpenCUDA(config, "0") creates a CUDA hardware frames pool through
FFmpeg, using the CUDA primary context on ordinal 0. Config must select
NV12 and a supported NVENC codec.

- AcquireCUDA returns a single outstanding encoder-owned NV12 surface
  lease with device addresses for Y and UV, plane pitches and the CUDA
  context. The producer writes directly into those planes using CUDA.
- EncodeCUDA synchronizes the CUDA context before submitting the hardware
  frame to libavcodec; no CPU-frame buffer or scaler is involved.
- On ErrAgain, the surface is still leased; drain packets then retry.
  On success the lease ends; the codec retains its own frame references.
  DiscardCUDA releases unused input. Flush requires no outstanding lease.
- The caller must serialize all encoder operations and ensure that GPU
  producers cannot access a surface after submission/discard/Close.
  Context-wide synchronization is conservative for this legacy
  encoder-owned surface path. The borrowed external-frame API below uses
  producer-controlled stream/event handoff. Reconfiguration beyond unchanged config
  requires encoder replacement. CPU Encoder.Encode is unsupported in
  a CUDA-surface encoder. Normal CPU-backed Open/New remain unchanged.

Hardware test TestCUDAHardwareSurfaces uses CUDA device-side memset
to write NV12, validates stale leases, and encodes eight H.264 access
units with a forced keyframe. It does not depend on WebGPU.

Generic external-memory/semaphore import is available in
[compute/interop/vulkancuda](../compute/interop/vulkancuda/README.md).


### Borrowed external CUDA frames

`ExternalCUDAEncoder` is implemented by the optional FFmpeg CUDA encoder.
`ExternalLayout` returns the retained CUDA context and an NVENC-compatible
pitch (derived from the CUDA device texture alignment). The producer must
provide a compatible NV12 device allocation, dimensions, pitch and size.
`EncodeExternalCUDA` borrows that exact pointer via an AVBufferRef and
returns a Completion token. The producer guarantees GPU writes are visible
before encoding; it may reuse a slot only after Completion.Ready (or encoder
Close). Completion.Close releases the caller's token, not the frame memory.
On ErrAgain drain and retry; no successful borrow was accepted.

Keep allocations and their mapping alive until encoder Close even when a
particular frame is no longer referenced: NVENC caches registered pointers.
The import/producer owns synchronization and memory. No CPU pixels or
additional CUDA frame copy are needed by this input path. go-render's
optional Vulkan bridge uses this API with binary external semaphores and
per-stream CUDA completion events.


## Audio codec

`codec/audio` defines 48 kHz PCM timing and timestamped encoded packets.
`codec/audio/opus` provides native libopus float32 encoders and decoders,
mono/stereo, variable Opus frame durations, packet duration inspection,
decoder reset, and packet-loss concealment. Both codec objects serialize
native access and require Close. Packets returned by Encode are owned.

```bash
go test -race -tags opus ./media/codec/audio/...
```

With CGO and the `opus` tag, Linux links libopus.so.0; macOS/Windows need a
linkable native opus library. The default build provides an unsupported
backend rather than a native dependency. Only Linux has been exercised here.
