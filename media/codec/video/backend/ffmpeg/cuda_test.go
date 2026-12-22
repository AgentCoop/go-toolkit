//go:build ffmpeg && cuda && cgo

package ffmpeg

import (
	"context"
	"errors"
	"io"
	"os"
	"testing"
	"time"

	"go-toolkit/media/codec/video"
	"go-toolkit/media/video/frame"
)

func TestCUDAHardwareSurfaces(t *testing.T) {
	if os.Getenv("TEST_NVENC") != "1" {
		t.Skip("set TEST_NVENC=1")
	}
	cfg := video.Config{Codec: video.H264, Width: 160, Height: 96, FrameRate: video.Rational{Num: 30, Den: 1}, PixelFormat: frame.NV12, Bitrate: 500000, MaxBitrate: 500000, GOPSize: 30}
	enc, err := OpenCUDA(cfg, Options{Encoder: "h264_nvenc"}, "0")
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	e := enc.(*encoder)
	ctx := context.Background()
	f, _ := frame.New(cfg.Width, cfg.Height, frame.NV12)
	if err = e.Encode(ctx, f); !errors.Is(err, video.ErrUnsupported) {
		t.Fatal(err)
	}
	var packets []video.Packet
	drain := func(end bool) {
		for {
			p, err := e.Receive(ctx)
			if errors.Is(err, video.ErrAgain) && !end {
				return
			}
			if errors.Is(err, io.EOF) && end {
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			packets = append(packets, p)
		}
	}
	x, err := e.AcquireCUDA(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = e.AcquireCUDA(ctx); !errors.Is(err, video.ErrAgain) {
		t.Fatal(err)
	}
	if err = e.DiscardCUDA(x); err != nil {
		t.Fatal(err)
	}
	if err = e.DiscardCUDA(x); !errors.Is(err, video.ErrInvalid) {
		t.Fatal(err)
	}
	for i := 0; i < 8; i++ {
		s, err := e.AcquireCUDA(ctx)
		if err != nil {
			t.Fatal(err)
		}
		if s.Lease == x.Lease || s.Y == 0 || s.UV == 0 || s.Context == 0 {
			t.Fatal("invalid CUDA lease")
		}
		if err = e.fillCUDA(s, byte(32+i*20), 128); err != nil {
			t.Fatal(err)
		}
		if i == 4 {
			if err = e.RequestKeyframe(); err != nil {
				t.Fatal(err)
			}
		}
		pts := time.Duration(i) * time.Second / 30
		if err = e.EncodeCUDA(ctx, s, pts); err != nil {
			t.Fatal(err)
		}
		if err = e.EncodeCUDA(ctx, s, pts); !errors.Is(err, video.ErrInvalid) {
			t.Fatal("stale lease", err)
		}
		drain(false)
	}
	if err = e.Flush(ctx); err != nil {
		t.Fatal(err)
	}
	drain(true)
	if len(packets) != 8 || !packets[0].Keyframe || !packets[4].Keyframe {
		t.Fatalf("packets %d / keyframe", len(packets))
	}
	for i, p := range packets {
		if len(p.Data) == 0 || i > 0 && p.PTS <= packets[i-1].PTS {
			t.Fatal("invalid packet", i)
		}
	}
	t.Logf("8 access units from CUDA-resident NV12 buffers; first and requested keyframes confirmed (%d bytes first packet)", len(packets[0].Data))
}
