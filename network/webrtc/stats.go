package webrtc

// NetworkStats reports server-side transport metrics, not input-to-photon
// latency. RTT is the current nominated ICE candidate pair's round trip.
type NetworkStats struct {
	State, ICEState                         string
	TWCCReports, REMBReports, TargetBitrate uint64
	RTTMillis                               float64
	BytesSent, BytesReceived                uint64
}

func (p *Peer) NetworkStats() NetworkStats {
	s := NetworkStats{State: p.pc.ConnectionState().String(), ICEState: p.pc.ICEConnectionState().String(), TWCCReports: p.twccReports.Load(), REMBReports: p.rembReports.Load(), TargetBitrate: p.target.Load()}
	if t := p.sender.Transport(); t != nil {
		if ice := t.ICETransport(); ice != nil {
			if pair, ok := ice.GetSelectedCandidatePairStats(); ok {
				s.RTTMillis = pair.CurrentRoundTripTime * 1000
				s.BytesSent = pair.BytesSent
				s.BytesReceived = pair.BytesReceived
			}
		}
	}
	return s
}
