package ivf

import (
	"encoding/binary"
	"go-toolkit/media/codec/video"
	"go-toolkit/media/video/frame"
	"os"
	"testing"
	"time"
)

func TestWriter(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "test")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	w, err := New(f, video.Config{Codec: video.AV1, Width: 320, Height: 240, FrameRate: video.Rational{Num: 30, Den: 1}, PixelFormat: frame.RGBA, Bitrate: 500000, GOPSize: 30})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		if err = w.WritePacket(video.Packet{Codec: video.AV1, PTS: time.Duration(i) * time.Second / 30, Data: []byte{1, 2}}); err != nil {
			t.Fatal(err)
		}
	}
	if err = w.Close(); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(f.Name())
	if err != nil {
		t.Fatal(err)
	}
	if string(data[:4]) != "DKIF" || string(data[8:12]) != "AV01" || binary.LittleEndian.Uint32(data[24:28]) != 2 || binary.LittleEndian.Uint64(data[50:58]) != 1 {
		t.Fatal(data)
	}
}
