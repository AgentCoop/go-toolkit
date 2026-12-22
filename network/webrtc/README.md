# WebRTC transport

Optional nested Go module (Go 1.24+, Pion WebRTC v4), separate from the
Go 1.23 root module. Use a local module replacement when working with
the sibling repo. Run its tests separately:

```bash
cd network/webrtc
go test -race ./...
go vet ./...
```

The peer wrapper provides gathered or trickle SDP offer/answer negotiation,
configurable ICE servers/policy and UDP port range, encoded video transmission, RTP
packetization with 90 kHz timestamp continuity across dropped raw frames,
RTCP keyframe requests, TWCC GCC feedback with REMB fallback, and ICE RTT. Video codec capabilities include
H.264, VP8, VP9 and AV1. H.264 is the tested live interoperability path.

User-defined data channels carry application messages using Pion's ordered,
unordered and partial-reliability options. The consuming application owns
authorization, signaling, channel protocol, session admission and world
state. This package does not implement signaling servers, authentication,
TURN deployment or SFU forwarding. Optional TWCC uses Pion's GCC
send-side estimator with a synchronous pacer to preserve the bounded upstream
output queue; the consuming application applies the estimated bitrate.
RTCP reports take priority over REMB for five seconds after TWCC activity.
Call AnswerTrickle with an OnICECandidate callback installed, send/receive
candidates via AddICECandidate, and use Answer for fully gathered ICE restart
offers. The application owns ICE generation policy and session recovery.



## Optional synchronized Opus audio

Set `Options.Audio` and provide a nonzero monotonic `Options.MediaEpoch`.
The peer adds an Opus stereo track with the same stream ID as the video
track. A consumer may register OnTrack for incoming microphone RTP, decode
and mix it, then call WriteAudioPacket with a single 20 ms Opus access unit
and relative PTS. Packet timestamps use the 48 kHz audio and 90 kHz video
clocks with independent random offsets. When audio is enabled the sender
emits compound RTCP sender reports with the same NTP time and CNAME for
both streams, replacing the default send-time-derived reports. Receiver
reports, NACK, TWCC and statistics remain enabled. This aligns media time
even when video encoding has variable delay. Actual receiver playout latency
also depends on network and decoder jitter.
