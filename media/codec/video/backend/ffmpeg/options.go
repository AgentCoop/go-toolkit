// Package ffmpeg provides native libavcodec encoders with CPU frame input.
// Build with -tags ffmpeg and FFmpeg development libraries (cgo).
package ffmpeg

import (
	"context"
	"fmt"
	"go-toolkit/media/codec/video"
	"time"
)

type Options struct{ Encoder string }

func SoftwareName(c video.Codec) string {
	switch c {
	case video.H264:
		return "libx264"
	case video.H265:
		return "libx265"
	case video.VP8:
		return "libvpx"
	case video.VP9:
		return "libvpx-vp9"
	case video.AV1:
		return "libaom-av1"
	}
	return ""
}
func New(c video.Config) (video.Encoder, error) {
	return Open(c, Options{Encoder: SoftwareName(c.Codec)})
}
func Factory(o Options) video.Factory {
	return func(c video.Config) (video.Encoder, error) { return Open(c, o) }
}
func unavailable(name string) error { return fmt.Errorf("%w: %s", video.ErrUnavailable, name) }

// CUDASurface is a borrowed encoder-owned NV12 device allocation. Device
// addresses and Context are opaque CUDA driver handles, never Go pointers.
// Write both planes in the stated context and finish GPU work before
// EncodeCUDA; successful submission or DiscardCUDA invalidates the lease.
// Do not retain or register addresses after the lease ends.
type CUDASurface struct {
	Lease           uint64
	Context         uintptr
	Y, UV           uint64
	YPitch, UVPitch int
	Width, Height   int
}

// CUDAEncoder accepts GPU-resident NV12 directly. Its methods (including
// surface acquisition and packet drain) must be serialized by the caller.
// The legacy CPU Encode method reports ErrUnsupported on this backend.
type CUDAEncoder interface {
	video.Encoder
	AcquireCUDA(context.Context) (CUDASurface, error)
	EncodeCUDA(context.Context, CUDASurface, time.Duration) error
	DiscardCUDA(CUDASurface) error
}

// ExternalCUDAFrame is a dedicated or otherwise stable NV12 device range
// in the encoder context. UV begins at Pointer+Pitch*Height. The caller
// must synchronize the producer before submission, and keep the allocation
// alive until encoder Close (NVENC caches registrations). Do not write to
// this allocation before the returned Completion is ready.
type ExternalCUDAFrame struct {
	Context              uintptr
	Pointer, Size        uint64
	Pitch, Width, Height int
}

// Completion observes AVBufferRef release after NVENC has unmapped input.
// Close drops the observer, not the underlying GPU allocation.
type Completion interface {
	Ready() bool
	Close() error
}
type ExternalCUDAEncoder interface {
	CUDAEncoder
	ExternalLayout() (context uintptr, pitch int, err error)
	EncodeExternalCUDA(context.Context, ExternalCUDAFrame, time.Duration) (Completion, error)
}
