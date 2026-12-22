package webrtc

import (
	"fmt"
	"time"

	"github.com/pion/interceptor"
	"github.com/pion/interceptor/pkg/report"
	"github.com/pion/rtcp"
	"github.com/pion/rtp"
	pion "github.com/pion/webrtc/v4"
	"go-toolkit/media/codec/audio"
)

var opusCapability = pion.RTPCodecCapability{
	MimeType: pion.MimeTypeOpus, ClockRate: 48000, Channels: 2,
	SDPFmtpLine: "minptime=10;useinbandfec=1;stereo=1;sprop-stereo=1",
}

// When audio is enabled, replace only the default sender report interceptor.
// The receiver, NACK, statistics and TWCC interceptors remain enabled. The
// sender reports below map both RTP clock domains to the same media epoch
// rather than deriving NTP time from variable encoder/packet delivery delay.
func synchronizedInterceptors(m *pion.MediaEngine, r *interceptor.Registry) error {
	if err := pion.ConfigureNack(m, r); err != nil {
		return err
	}
	receiver, err := report.NewReceiverInterceptor()
	if err != nil {
		return err
	}
	r.Add(receiver)
	if err = pion.ConfigureSimulcastExtensionHeaders(m); err != nil {
		return err
	}
	if err = pion.ConfigureStatsInterceptor(r); err != nil {
		return err
	}
	return pion.ConfigureTWCCSender(m, r)
}

type rtpClock struct {
	base            uint32
	packets, octets uint32
	lastPTS         time.Duration
	have            bool
}

func (c *rtpClock) record(payload int, pts time.Duration) {
	c.packets++
	c.octets += uint32(payload)
	c.lastPTS = pts
	c.have = true
}
func rateTicks(v time.Duration, rate uint64) uint64 {
	if v < 0 {
		return 0
	}
	return uint64(v/time.Second)*rate + (uint64(v%time.Second)*rate+uint64(time.Second)/2)/uint64(time.Second)
}
func ntpTime(t time.Time) uint64 {
	sec := uint64(t.Unix() + 2208988800)
	return sec<<32 | uint64(t.Nanosecond())*(1<<32)/1_000_000_000
}
func (c rtpClock) report(ssrc uint32, epoch, now time.Time, rate uint64) *rtcp.SenderReport {
	return &rtcp.SenderReport{SSRC: ssrc, NTPTime: ntpTime(epoch.Add(now.Sub(epoch))), RTPTime: c.base + uint32(rateTicks(now.Sub(epoch), rate)), PacketCount: c.packets, OctetCount: c.octets}
}
func (p *Peer) initAudio(streamID string) error {
	track, err := pion.NewTrackLocalStaticRTP(opusCapability, "audio", streamID)
	if err != nil {
		return err
	}
	sender, err := p.pc.AddTrack(track)
	if err != nil {
		return err
	}
	p.audioTrack, p.audioSender = track, sender
	p.audioSeq = rtp.NewRandomSequencer()
	go func() {
		for {
			if _, _, err := sender.ReadRTCP(); err != nil {
				return
			}
		}
	}()
	return nil
}

// WriteAudioPacket sends one 20 ms Opus access unit. Timestamp gaps preserve
// elapsed media time when the mixer or connection skipped blocks. The audio
// SSRC shares the video stream ID/CNAME for receiver-side synchronization.
func (p *Peer) WriteAudioPacket(pkt audio.Packet) error {
	if p.audioTrack == nil {
		return audio.ErrUnsupported
	}
	p.audioMu.Lock()
	defer p.audioMu.Unlock()
	if p.pc.ConnectionState() != pion.PeerConnectionStateConnected {
		return fmt.Errorf("webrtc: not connected")
	}
	if len(pkt.Data) == 0 || len(pkt.Data) > 1180 || pkt.PTS < 0 || pkt.Duration != audio.FrameDuration {
		return audio.ErrInvalid
	}
	c := &p.audioClock
	if c.have && pkt.PTS < c.lastPTS+audio.FrameDuration {
		return audio.ErrInvalid
	}
	marker := !c.have || pkt.PTS > c.lastPTS+audio.FrameDuration
	r := &rtp.Packet{Header: rtp.Header{Version: 2, Marker: marker, PayloadType: 111, SequenceNumber: p.audioSeq.NextSequenceNumber(), Timestamp: c.base + uint32(rateTicks(pkt.PTS, 48000))}, Payload: pkt.Data}
	if err := p.audioTrack.WriteRTP(r); err != nil {
		return err
	}
	c.record(len(pkt.Data), pkt.PTS)
	return nil
}
func (p *Peer) sendSyncReports() {
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	defer close(p.reportDone)
	for {
		select {
		case <-p.reportStop:
			return
		case now := <-ticker.C:
			if p.pc.ConnectionState() != pion.PeerConnectionStateConnected {
				continue
			}
			p.mu.Lock()
			v := p.videoClock
			p.mu.Unlock()
			p.audioMu.Lock()
			a := p.audioClock
			p.audioMu.Unlock()
			packets := []rtcp.Packet{}
			descriptions := &rtcp.SourceDescription{}
			add := func(clock rtpClock, sender *pion.RTPSender, rate uint64) {
				if !clock.have || sender == nil {
					return
				}
				enc := sender.GetParameters().Encodings
				if len(enc) == 0 {
					return
				}
				ssrc := uint32(enc[0].SSRC)
				packets = append(packets, clock.report(ssrc, p.epoch, now, rate))
				descriptions.Chunks = append(descriptions.Chunks, rtcp.NewCNAMESourceDescription(ssrc, p.streamID).Chunks[0])
			}
			add(v, p.sender, 90000)
			add(a, p.audioSender, 48000)
			if len(packets) > 0 {
				packets = append(packets, descriptions)
				_ = p.pc.WriteRTCP(packets)
			}
		}
	}
}
