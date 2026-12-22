//go:build !opus || !cgo || (!linux && !darwin && !windows)

package opus

import "go-toolkit/media/codec/audio"

func Available() bool                                   { return false }
func NewEncoder(channels, bitrate int) (Encoder, error) { return nil, audio.ErrUnsupported }
func NewDecoder(channels int) (Decoder, error)          { return nil, audio.ErrUnsupported }
func PacketSamples([]byte) (int, error)                 { return 0, audio.ErrUnsupported }
