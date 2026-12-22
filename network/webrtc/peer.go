// Package webrtc adapts encoded video to Pion WebRTC. Signaling,
// authentication, camera ownership and channel policy belong to the consumer.
package webrtc

import (
	"context"
	"fmt"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"time"

	"github.com/pion/interceptor"
	"github.com/pion/interceptor/pkg/cc"
	"github.com/pion/interceptor/pkg/gcc"
	"github.com/pion/rtcp"
	"github.com/pion/rtp"
	"github.com/pion/rtp/codecs"
	pion "github.com/pion/webrtc/v4"
	"go-toolkit/media/codec/video"
)

type Options struct {
	Codec             video.Codec
	ICE               []pion.ICEServer
	ICEPolicy         pion.ICETransportPolicy
	UDPMin, UDPMax    uint16
	TWCC              bool
	InitialBitrate    uint64
	TrackID, StreamID string
	Audio             bool      // optional bidirectional Opus media
	MediaEpoch        time.Time // shared monotonic epoch; required for synchronized audio/video
	// Feedback callbacks run on the RTCP reader goroutine; must not block.
	OnKeyframe func()
	OnBitrate  func(uint64)
}
type Peer struct {
	pc                               *pion.PeerConnection
	track                            *pion.TrackLocalStaticRTP
	packetizer                       rtp.Packetizer
	codec                            video.Codec
	mu                               sync.Mutex
	lastEnd, lastPTS                 uint64
	have                             bool
	closeOnce                        sync.Once
	closeErr                         error
	negotiation                      sync.Mutex
	sender                           *pion.RTPSender
	twccReports, rembReports, target atomic.Uint64
	lastTWCC                         atomic.Int64
	audioTrack                       *pion.TrackLocalStaticRTP
	audioSender                      *pion.RTPSender
	audioSeq                         rtp.Sequencer
	audioMu                          sync.Mutex
	videoClock, audioClock           rtpClock
	epoch                            time.Time
	streamID                         string
	reportStop, reportDone           chan struct{}
}

func capability(c video.Codec) (pion.RTPCodecCapability, rtp.Payloader, error) {
	cap := pion.RTPCodecCapability{ClockRate: 90000, RTCPFeedback: []pion.RTCPFeedback{{Type: "nack"}, {Type: "nack", Parameter: "pli"}, {Type: "ccm", Parameter: "fir"}, {Type: "goog-remb"}}}
	var pay rtp.Payloader
	switch c {
	case video.H264:
		cap.MimeType = pion.MimeTypeH264
		cap.SDPFmtpLine = "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f"
		pay = &codecs.H264Payloader{}
	case video.VP8:
		cap.MimeType = pion.MimeTypeVP8
		pay = &codecs.VP8Payloader{}
	case video.VP9:
		cap.MimeType = pion.MimeTypeVP9
		cap.SDPFmtpLine = "profile-id=0"
		pay = &codecs.VP9Payloader{}
	case video.AV1:
		cap.MimeType = pion.MimeTypeAV1
		pay = &codecs.AV1Payloader{}
	default:
		return cap, nil, video.ErrUnsupported
	}
	return cap, pay, nil
}
func New(o Options) (*Peer, error) {
	cap, pay, err := capability(o.Codec)
	if err != nil {
		return nil, err
	}
	if o.TrackID == "" {
		o.TrackID = "video"
	}
	if o.StreamID == "" {
		o.StreamID = "render"
	}
	m := &pion.MediaEngine{}
	if err = m.RegisterCodec(pion.RTPCodecParameters{RTPCodecCapability: cap, PayloadType: 96}, pion.RTPCodecTypeVideo); err != nil {
		return nil, err
	}
	if o.Audio {
		if o.MediaEpoch.IsZero() {
			return nil, video.ErrInvalid
		}
		if err = m.RegisterCodec(pion.RTPCodecParameters{RTPCodecCapability: opusCapability, PayloadType: 111}, pion.RTPCodecTypeAudio); err != nil {
			return nil, err
		}
	}
	ir := &interceptor.Registry{}
	var estimator cc.BandwidthEstimator
	if o.TWCC {
		rate := int(o.InitialBitrate)
		if rate < 200000 || rate > 12000000 {
			rate = 2000000
		}
		controller, e := cc.NewInterceptor(func() (cc.BandwidthEstimator, error) {
			// Synchronous sender keeps the existing bounded encoded-output path:
			// Pion's default leaky-bucket pacer queues without a capacity limit.
			return gcc.NewSendSideBWE(gcc.SendSideBWEInitialBitrate(rate), gcc.SendSideBWEMinBitrate(200000), gcc.SendSideBWEMaxBitrate(12000000), gcc.SendSideBWEPacer(gcc.NewNoOpPacer()))
		})
		if e != nil {
			return nil, e
		}
		controller.OnNewPeerConnection(func(_ string, b cc.BandwidthEstimator) { estimator = b })
		ir.Add(controller)
		if e = pion.ConfigureTWCCHeaderExtensionSender(m, ir); e != nil {
			return nil, e
		}
	}
	if o.Audio {
		err = synchronizedInterceptors(m, ir)
	} else {
		err = pion.RegisterDefaultInterceptors(m, ir)
	}
	if err != nil {
		return nil, err
	}
	var settings pion.SettingEngine
	if o.UDPMin != 0 || o.UDPMax != 0 {
		if o.UDPMin == 0 || o.UDPMax == 0 {
			return nil, video.ErrInvalid
		}
		if err = settings.SetEphemeralUDPPortRange(o.UDPMin, o.UDPMax); err != nil {
			return nil, err
		}
	}
	api := pion.NewAPI(pion.WithMediaEngine(m), pion.WithInterceptorRegistry(ir), pion.WithSettingEngine(settings))
	pc, err := api.NewPeerConnection(pion.Configuration{ICEServers: o.ICE, ICETransportPolicy: o.ICEPolicy})
	if err != nil {
		return nil, err
	}
	p := &Peer{pc: pc, codec: o.Codec, packetizer: rtp.NewPacketizer(1200, 96, 0, pay, rtp.NewRandomSequencer(), 90000)}
	p.track, err = pion.NewTrackLocalStaticRTP(cap, o.TrackID, o.StreamID)
	if err != nil {
		pc.Close()
		return nil, err
	}
	sender, err := pc.AddTrack(p.track)
	if err != nil {
		pc.Close()
		return nil, err
	}
	p.sender = sender
	if o.Audio {
		p.epoch, p.streamID = o.MediaEpoch, o.StreamID
		p.videoClock.base, p.audioClock.base = rand.Uint32(), rand.Uint32()
		if err = p.initAudio(o.StreamID); err != nil {
			pc.Close()
			return nil, err
		}
		p.reportStop, p.reportDone = make(chan struct{}), make(chan struct{})
		go p.sendSyncReports()
	}
	go func() {
		for {
			pkts, _, err := sender.ReadRTCP()
			if err != nil {
				return
			}
			for _, pkt := range pkts {
				switch v := pkt.(type) {
				case *rtcp.PictureLossIndication, *rtcp.FullIntraRequest:
					if o.OnKeyframe != nil {
						o.OnKeyframe()
					}
				case *rtcp.TransportLayerCC:
					if estimator != nil {
						p.twccReports.Add(1)
						p.lastTWCC.Store(time.Now().UnixNano())
						rate := uint64(estimator.GetTargetBitrate())
						p.target.Store(rate)
						if o.OnBitrate != nil {
							o.OnBitrate(rate)
						}
					}
				case *rtcp.ReceiverEstimatedMaximumBitrate:
					if v.Bitrate >= 1 && v.Bitrate <= 500_000_000 {
						p.rembReports.Add(1)
						if time.Since(time.Unix(0, p.lastTWCC.Load())) > 5*time.Second {
							rate := uint64(v.Bitrate)
							p.target.Store(rate)
							if o.OnBitrate != nil {
								o.OnBitrate(rate)
							}
						}
					}
				}
			}
		}
	}()
	return p, nil
}
func (p *Peer) Connection() *pion.PeerConnection { return p.pc }

// DataChannel permits application-defined reliable/unreliable ordered/unordered channels.
func (p *Peer) DataChannel(label string, init *pion.DataChannelInit) (*pion.DataChannel, error) {
	if label == "" || len(label) > 128 {
		return nil, video.ErrInvalid
	}
	return p.pc.CreateDataChannel(label, init)
}
func (p *Peer) OnDataChannel(fn func(*pion.DataChannel)) { p.pc.OnDataChannel(fn) }
func (p *Peer) local(ctx context.Context, sdp pion.SessionDescription) (pion.SessionDescription, error) {
	gather := pion.GatheringCompletePromise(p.pc)
	if err := p.pc.SetLocalDescription(sdp); err != nil {
		return pion.SessionDescription{}, err
	}
	select {
	case <-ctx.Done():
		return pion.SessionDescription{}, ctx.Err()
	case <-gather:
	}
	d := p.pc.LocalDescription()
	if d == nil {
		return pion.SessionDescription{}, fmt.Errorf("webrtc: no local description")
	}
	return *d, nil
}
func (p *Peer) Offer(ctx context.Context) (pion.SessionDescription, error) {
	p.negotiation.Lock()
	defer p.negotiation.Unlock()
	d, err := p.pc.CreateOffer(nil)
	if err != nil {
		return d, err
	}
	return p.local(ctx, d)
}
func (p *Peer) Answer(ctx context.Context, offer pion.SessionDescription) (pion.SessionDescription, error) {
	p.negotiation.Lock()
	defer p.negotiation.Unlock()
	return p.answer(ctx, offer, false)
}

// AnswerTrickle publishes SDP immediately; use OnICECandidate for subsequent candidates.
func (p *Peer) AnswerTrickle(ctx context.Context, offer pion.SessionDescription) (pion.SessionDescription, error) {
	p.negotiation.Lock()
	defer p.negotiation.Unlock()
	return p.answer(ctx, offer, true)
}
func (p *Peer) answer(ctx context.Context, offer pion.SessionDescription, trickle bool) (pion.SessionDescription, error) {
	if err := ctx.Err(); err != nil {
		return pion.SessionDescription{}, err
	}
	if offer.Type != pion.SDPTypeOffer {
		return pion.SessionDescription{}, video.ErrInvalid
	}
	if err := p.pc.SetRemoteDescription(offer); err != nil {
		return pion.SessionDescription{}, err
	}
	d, err := p.pc.CreateAnswer(nil)
	if err != nil {
		return d, err
	}
	if trickle {
		if err = p.pc.SetLocalDescription(d); err != nil {
			return d, err
		}
		return d, nil
	}
	return p.local(ctx, d)
}
func (p *Peer) AddICECandidate(candidate pion.ICECandidateInit) error {
	p.negotiation.Lock()
	defer p.negotiation.Unlock()
	return p.pc.AddICECandidate(candidate)
}
func (p *Peer) AcceptAnswer(answer pion.SessionDescription) error {
	p.negotiation.Lock()
	defer p.negotiation.Unlock()
	if answer.Type != pion.SDPTypeAnswer {
		return video.ErrInvalid
	}
	return p.pc.SetRemoteDescription(answer)
}
func ticks(v time.Duration) uint64 {
	return uint64(v/time.Second)*90000 + (uint64(v%time.Second)*90000+uint64(time.Second)/2)/uint64(time.Second)
}

// WritePacket preserves presentation-time gaps when input frames were dropped.
// A packet is one encoded access unit, Annex B for H.264. No output is written
// until ICE/DTLS is connected. The caller should request an IDR upon connection.
func (p *Peer) WritePacket(pkt video.Packet) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.pc.ConnectionState() != pion.PeerConnectionStateConnected {
		return fmt.Errorf("webrtc: not connected")
	}
	if pkt.Codec != p.codec || len(pkt.Data) == 0 || pkt.PTS < 0 || pkt.Duration <= 0 {
		return video.ErrInvalid
	}
	pts, dur := ticks(pkt.PTS), ticks(pkt.Duration)
	if dur == 0 {
		dur = 1
	}
	if p.have {
		if pts <= p.lastPTS {
			return fmt.Errorf("%w: RTP timestamp order", video.ErrInvalid)
		}
		if pts != p.lastEnd {
			p.packetizer.SkipSamples(uint32(pts - p.lastEnd))
		}
	}
	for _, r := range p.packetizer.Packetize(pkt.Data, uint32(dur)) {
		if p.audioTrack != nil {
			r.Timestamp = p.videoClock.base + uint32(pts)
		}
		if err := p.track.WriteRTP(r); err != nil {
			return err
		}
		if p.audioTrack != nil {
			p.videoClock.record(len(r.Payload), pkt.PTS)
		}
	}
	p.have = true
	p.lastPTS = pts
	p.lastEnd = pts + dur
	return nil
}
func (p *Peer) Close() error {
	p.closeOnce.Do(func() {
		if p.reportStop != nil {
			close(p.reportStop)
		}
		p.closeErr = p.pc.Close()
		if p.reportDone != nil {
			<-p.reportDone
		}
	})
	return p.closeErr
}
