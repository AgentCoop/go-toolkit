// Package audio describes fixed-rate PCM and timestamped encoded audio.
package audio

import (
	"errors"
	"time"
)

const SampleRate = 48000
const FrameSamples = 960 // 20 ms at the Opus RTP clock rate
const FrameDuration = 20 * time.Millisecond

var ErrInvalid = errors.New("audio: invalid configuration or frame")
var ErrUnsupported = errors.New("audio: codec unavailable in this build")
var ErrClosed = errors.New("audio: codec closed")

// Packet holds one encoded access unit and a presentation timestamp relative
// to the same monotonic session epoch as video.
type Packet struct {
	Data          []byte
	PTS, Duration time.Duration
}
