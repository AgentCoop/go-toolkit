// Package nvenc selects hardware encoders through the FFmpeg native adapter.
package nvenc

import (
	"fmt"
	"go-toolkit/media/codec/video"
	"go-toolkit/media/codec/video/backend/ffmpeg"
)

func Name(c video.Codec) string {
	switch c {
	case video.H264:
		return "h264_nvenc"
	case video.H265:
		return "hevc_nvenc"
	case video.AV1:
		return "av1_nvenc"
	}
	return ""
}
func New(c video.Config) (video.Encoder, error) {
	n := Name(c.Codec)
	if n == "" {
		return nil, fmt.Errorf("%w: NVENC codec %s", video.ErrUnsupported, c.Codec)
	}
	return ffmpeg.Open(c, ffmpeg.Options{Encoder: n})
}
func Available(c video.Codec) bool { return Name(c) != "" && ffmpeg.Available(Name(c)) }

// OpenCUDA opens an encoder-owned CUDA hardware frames pool for NV12 input.
// Build with ffmpeg and cuda tags. device is the CUDA ordinal.
func OpenCUDA(c video.Config, device string) (ffmpeg.CUDAEncoder, error) {
	n := Name(c.Codec)
	if n == "" {
		return nil, video.ErrUnsupported
	}
	return ffmpeg.OpenCUDA(c, ffmpeg.Options{Encoder: n}, device)
}
