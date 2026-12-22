package stream

import (
	"context"
	"go-toolkit/media/codec/video"
	"go-toolkit/media/video/frame"
	"io"
	"testing"
	"time"
)

type fake struct {
	pending *video.Packet
	ended   bool
	key     bool
	gate    <-chan struct{}
}

func (f *fake) Encode(ctx context.Context, fr frame.Frame) error {
	if f.gate != nil {
		select {
		case <-f.gate:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if f.pending != nil {
		return video.ErrAgain
	}
	f.pending = &video.Packet{Data: []byte{fr.Data[0]}, PTS: fr.PTS, Duration: time.Second / 30, Keyframe: f.key}
	f.key = false
	return nil
}
func (f *fake) Receive(context.Context) (video.Packet, error) {
	if f.pending != nil {
		p := *f.pending
		f.pending = nil
		return p, nil
	}
	if f.ended {
		return video.Packet{}, io.EOF
	}
	return video.Packet{}, video.ErrAgain
}
func (f *fake) Flush(context.Context) error                     { f.ended = true; return nil }
func (f *fake) Reconfigure(context.Context, video.Config) error { return video.ErrUnsupported }
func (f *fake) RequestKeyframe() error                          { f.key = true; return nil }
func (f *fake) Close() error                                    { return nil }
func config() video.Config {
	return video.Config{Codec: video.H264, Width: 2, Height: 2, FrameRate: video.Rational{Num: 30, Den: 1}, PixelFormat: frame.RGBA, Bitrate: 100000, GOPSize: 30}
}
func TestLatestAndFinish(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), time.Second*3)
	defer cancel()
	gate := make(chan struct{})
	s, err := New(ctx, func(video.Config) (video.Encoder, error) { return &fake{gate: gate}, nil }, config(), 2)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	f, _ := frame.New(2, 2, frame.RGBA)
	for i := 0; i < 100; i++ {
		f.PTS = time.Duration(i) * time.Millisecond
		f.Data[0] = byte(i)
		if err = s.Submit(f); err != nil {
			t.Fatal(err)
		}
	}
	close(gate)
	go s.Finish(ctx)
	var last video.Packet
	for p := range s.Packets() {
		last = p
	}
	if last.Data[0] != 99 || s.Stats().Dropped < 97 || s.Stats().Encoded > 2 {
		t.Fatalf("stats %+v last %v", s.Stats(), last)
	}
	if s.Err() != nil {
		t.Fatal(s.Err())
	}
}
func TestReconfigure(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), time.Second*3)
	defer cancel()
	s, err := New(ctx, func(video.Config) (video.Encoder, error) { return &fake{}, nil }, config(), 2)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	c := config()
	c.Bitrate *= 2
	if err = s.Reconfigure(ctx, c); err != nil {
		t.Fatal(err)
	}
	f, _ := frame.New(2, 2, frame.RGBA)
	if err = s.Submit(f); err != nil {
		t.Fatal(err)
	}
	select {
	case p := <-s.Packets():
		if !p.Keyframe {
			t.Fatal("missing keyframe after reopen")
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if s.Config() != c || s.Stats().Reconfigurations != 1 {
		t.Fatal(s.Stats())
	}
}
