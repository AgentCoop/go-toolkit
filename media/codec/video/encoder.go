// Package video defines codec-independent, low-latency video encoding.
package video

import (
	"context"
	"errors"
	"fmt"
	"go-toolkit/media/video/frame"
	"time"
)

type Codec string

const (
	H264 Codec = "h264"
	H265 Codec = "hevc"
	VP8  Codec = "vp8"
	VP9  Codec = "vp9"
	AV1  Codec = "av1"
)

type Rational struct{ Num, Den int }
type Config struct {
	Codec               Codec
	Width, Height       int
	FrameRate           Rational
	PixelFormat         frame.PixelFormat
	Bitrate, MaxBitrate uint64
	GOPSize             int
}

func (c Config) Validate() error {
	switch c.Codec {
	case H264, H265, VP8, VP9, AV1:
	default:
		return ErrInvalid
	}
	if c.Width <= 0 || c.Height <= 0 || c.Width > 8192 || c.Height > 8192 || c.Width%2 != 0 || c.Height%2 != 0 || c.FrameRate.Num <= 0 || c.FrameRate.Den <= 0 || c.FrameRate.Num > 120000 || c.FrameRate.Den > 10000 || float64(c.FrameRate.Num)/float64(c.FrameRate.Den) < 1 || float64(c.FrameRate.Num)/float64(c.FrameRate.Den) > 240 || c.Bitrate < 1000 || c.Bitrate > 500_000_000 || c.MaxBitrate > 500_000_000 || c.MaxBitrate != 0 && c.MaxBitrate < c.Bitrate || c.GOPSize < 1 || c.GOPSize > 36000 {
		return fmt.Errorf("%w: config", ErrInvalid)
	}
	switch c.PixelFormat {
	case frame.RGBA, frame.BGRA, frame.I420, frame.NV12:
	default:
		return ErrInvalid
	}
	return nil
}
func (c Config) FrameDuration() time.Duration {
	return time.Duration(int64(time.Second) * int64(c.FrameRate.Den) / int64(c.FrameRate.Num))
}

type Packet struct {
	Codec              Codec
	Data               []byte // owned complete encoded packet/access unit
	PTS, DTS, Duration time.Duration
	Keyframe           bool
}

var (
	ErrAgain       = errors.New("video encoder: drain or supply input")
	ErrClosed      = errors.New("video encoder: closed")
	ErrInvalid     = errors.New("video encoder: invalid argument")
	ErrUnsupported = errors.New("video encoder: unsupported operation")
	ErrUnavailable = errors.New("video encoder: backend unavailable")
)

// Encoder methods are serialized by the caller. Encode borrows Frame.Data
// only until it returns. ErrAgain means the input was not accepted: receive
// pending packets and retry. Receive returns ErrAgain when input is needed,
// and io.EOF after successful Flush and complete drain. Flush may return
// ErrAgain; drain and retry. Reconfigure may report ErrUnsupported.
type Encoder interface {
	Encode(context.Context, frame.Frame) error
	Receive(context.Context) (Packet, error)
	Reconfigure(context.Context, Config) error
	RequestKeyframe() error
	Flush(context.Context) error
	Close() error
}
type Factory func(Config) (Encoder, error)
