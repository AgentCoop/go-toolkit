//go:build !ffmpeg || !cgo

package ffmpeg

import "go-toolkit/media/codec/video"

func Open(c video.Config, o Options) (video.Encoder, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return nil, unavailable("rebuild with -tags ffmpeg and CGO_ENABLED=1")
}
func Available(name string) bool { return false }

func OpenCUDA(c video.Config, o Options, device string) (CUDAEncoder, error) {
	return nil, unavailable("CUDA surfaces: build with -tags 'ffmpeg cuda' and CGO_ENABLED=1")
}
