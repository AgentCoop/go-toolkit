// Package opus implements native libopus encoding and decoding. Build with
// -tags opus and CGO_ENABLED=1; Linux uses the versioned libopus runtime library.
package opus

import "go-toolkit/media/codec/audio"

const MaxSamples = 5760 // 120 ms
const MaxPacket = 4096

// Encoder encodes interleaved 48 kHz float32 PCM.
type Encoder interface {
	Encode([]float32) ([]byte, error)
	Close() error
}

// Decoder converts Opus to interleaved 48 kHz float32 PCM. The output channel
// count is chosen by the decoder; mono decoding downmixes stereo input.
type Decoder interface {
	Decode(packet []byte, pcm []float32) (int, error) // samples per channel
	Conceal(samples int, pcm []float32) (int, error)
	Reset() error
	Close() error
}

func validChannels(channels int) bool { return channels == 1 || channels == 2 }
func validFrame(n int) bool {
	switch n {
	case 120, 240, 480, 960, 1920, 2880:
		return true
	}
	return false
}
func validDecode(n int) bool { return n >= 120 && n <= MaxSamples && n%120 == 0 }
func validateEncoder(channels, bitrate int) error {
	if !validChannels(channels) || bitrate < 6000 || bitrate > 256000 {
		return audio.ErrInvalid
	}
	return nil
}
