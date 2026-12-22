package webrtc

import (
	"context"
	"github.com/pion/rtcp"
	"github.com/pion/webrtc/v4"
	"go-toolkit/media/codec/video"
	"testing"
	"time"
)

func TestLoopback(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	key := make(chan struct{}, 1)
	p, err := New(Options{Codec: video.H264, OnKeyframe: func() {
		select {
		case key <- struct{}{}:
		default:
		}
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	recv, err := webrtc.NewPeerConnection(webrtc.Configuration{})
	if err != nil {
		t.Fatal(err)
	}
	defer recv.Close()
	got := make(chan uint32, 8)
	ssrc := make(chan uint32, 1)
	recv.OnTrack(func(track *webrtc.TrackRemote, _ *webrtc.RTPReceiver) {
		ssrc <- uint32(track.SSRC())
		for {
			r, _, err := track.ReadRTP()
			if err != nil {
				return
			}
			if r.Marker {
				select {
				case got <- r.Timestamp:
				default:
				}
			}
		}
	})
	msg := make(chan string, 1)
	p.OnDataChannel(func(dc *webrtc.DataChannel) {
		dc.OnMessage(func(m webrtc.DataChannelMessage) {
			select {
			case msg <- string(m.Data):
			default:
			}
		})
	})
	if _, err = recv.AddTransceiverFromKind(webrtc.RTPCodecTypeVideo, webrtc.RTPTransceiverInit{Direction: webrtc.RTPTransceiverDirectionRecvonly}); err != nil {
		t.Fatal(err)
	}
	ordered := false
	retries := uint16(0)
	dc, err := recv.CreateDataChannel("input", &webrtc.DataChannelInit{Ordered: &ordered, MaxRetransmits: &retries})
	if err != nil {
		t.Fatal(err)
	}
	ready := make(chan struct{})
	dc.OnOpen(func() { close(ready) })
	offer, err := recv.CreateOffer(nil)
	if err != nil {
		t.Fatal(err)
	}
	gather := webrtc.GatheringCompletePromise(recv)
	if err = recv.SetLocalDescription(offer); err != nil {
		t.Fatal(err)
	}
	select {
	case <-gather:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	answer, err := p.Answer(ctx, *recv.LocalDescription())
	if err != nil {
		t.Fatal(err)
	}
	if err = recv.SetRemoteDescription(answer); err != nil {
		t.Fatal(err)
	}
	select {
	case <-ready:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if err = dc.SendText("move"); err != nil {
		t.Fatal(err)
	}
	select {
	case m := <-msg:
		if m != "move" {
			t.Fatal(m)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	for p.Connection().ConnectionState() != webrtc.PeerConnectionStateConnected {
		select {
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-time.After(10 * time.Millisecond):
		}
	}
	for _, ts := range []time.Duration{0, 100 * time.Millisecond} {
		if err = p.WritePacket(video.Packet{Codec: video.H264, PTS: ts, Duration: time.Second / 30, Data: []byte{0, 0, 0, 1, 0x65, 0x88, 0x84}, Keyframe: true}); err != nil {
			t.Fatal(err)
		}
	}
	var a, b uint32
	select {
	case a = <-got:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	select {
	case b = <-got:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if b-a != 9000 {
		t.Fatalf("RTP timestamp gap: %d", b-a)
	}
	select {
	case id := <-ssrc:
		if err = recv.WriteRTCP([]rtcp.Packet{&rtcp.PictureLossIndication{MediaSSRC: id}}); err != nil {
			t.Fatal(err)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	select {
	case <-key:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	t.Log("RTP video, timestamp gaps, unreliable input channel and RTCP PLI passed")
}
