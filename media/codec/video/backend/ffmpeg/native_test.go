//go:build ffmpeg && cgo

package ffmpeg_test

import (
	"context"
	"errors"
	"go-toolkit/media/codec/video"
	"go-toolkit/media/codec/video/backend/ffmpeg"
	"go-toolkit/media/codec/video/backend/nvenc"
	"go-toolkit/media/video/frame"
	"io"
	"os"
	"testing"
	"time"
)

func run(t *testing.T, factory video.Factory, codec video.Codec) {
	t.Helper()
	cfg := video.Config{Codec: codec, Width: 160, Height: 96, FrameRate: video.Rational{Num: 30, Den: 1}, PixelFormat: frame.RGBA, Bitrate: 500000, MaxBitrate: 750000, GOPSize: 60}
	e, err := factory(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	ctx := context.Background()
	f, _ := frame.New(cfg.Width, cfg.Height, cfg.PixelFormat)
	var packets []video.Packet
	drain := func(end bool) {
		t.Helper()
		for {
			p, err := e.Receive(ctx)
			if errors.Is(err, video.ErrAgain) {
				if end {
					t.Fatal("not flushed")
				}
				return
			}
			if errors.Is(err, io.EOF) {
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			packets = append(packets, p)
		}
	}
	for i := 0; i < 8; i++ {
		f.PTS = time.Duration(i) * time.Second / 30
		for j := 0; j < len(f.Data); j += 4 {
			f.Data[j] = byte(j + i*10)
			f.Data[j+1] = byte(i * 20)
			f.Data[j+2] = byte(j / 320)
			f.Data[j+3] = 255
		}
		if i == 4 {
			if err = e.RequestKeyframe(); err != nil {
				t.Fatal(err)
			}
		}
		if err = e.Encode(ctx, f); err != nil {
			t.Fatal(err)
		}
		drain(false)
	}
	if err = e.Flush(ctx); err != nil {
		t.Fatal(err)
	}
	drain(true)
	if len(packets) != 8 || !packets[0].Keyframe || !packets[4].Keyframe {
		t.Fatalf("unexpected packet count or missing requested keyframe: %d packets", len(packets))
	}
	for i, p := range packets {
		if len(p.Data) == 0 || p.Codec != codec || p.Duration <= 0 || i > 0 && p.PTS <= packets[i-1].PTS {
			t.Fatal("invalid packet", i)
		}
	}
	t.Logf("%s: %d packets, first/forced keyframes; %d bytes in first packet", codec, len(packets), len(packets[0].Data))
}
func TestSoftware(t *testing.T) {
	for _, c := range []video.Codec{video.H264, video.H265, video.VP8, video.VP9, video.AV1} {
		t.Run(string(c), func(t *testing.T) {
			if !ffmpeg.Available(ffmpeg.SoftwareName(c)) {
				t.Skip("not built in FFmpeg")
			}
			run(t, ffmpeg.New, c)
		})
	}
}
func TestNVENC(t *testing.T) {
	if os.Getenv("TEST_NVENC") != "1" {
		t.Skip("set TEST_NVENC=1 to require hardware")
	}
	run(t, nvenc.New, video.H264)
}
