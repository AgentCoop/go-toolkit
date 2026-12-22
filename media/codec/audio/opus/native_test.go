//go:build opus && cgo && (linux || darwin || windows)

package opus

import (
	"go-toolkit/media/codec/audio"
	"math"
	"testing"
)

func TestOpusRoundTrip(t *testing.T) {
	for _, ch := range []int{1, 2} {
		e, err := NewEncoder(ch, 64000)
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		d, err := NewDecoder(ch)
		if err != nil {
			t.Fatal(err)
		}
		defer d.Close()
		pcm := make([]float32, audio.FrameSamples*ch)
		for i := range pcm {
			pcm[i] = .3 * float32(math.Sin(2*math.Pi*440*float64(i/ch)/48000))
		}
		out := make([]float32, len(pcm))
		for i := 0; i < 5; i++ {
			p, err := e.Encode(pcm)
			if err != nil {
				t.Fatal(err)
			}
			n, err := d.Decode(p, out)
			if err != nil || n != audio.FrameSamples {
				t.Fatalf("%d %v", n, err)
			}
		}
		var energy float64
		for _, v := range out {
			energy += float64(v * v)
		}
		if energy/float64(len(out)) < .001 {
			t.Fatal("silent decoded tone")
		}
		if n, err := d.Conceal(960, out); n != 960 || err != nil {
			t.Fatal(n, err)
		}
		if _, err := d.Decode(nil, out); err == nil {
			t.Fatal("accepted empty packet")
		}
	}
}
