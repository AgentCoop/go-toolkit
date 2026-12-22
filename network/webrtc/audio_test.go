package webrtc

import (
	"testing"
	"time"
)

func TestCommonMediaClock(t *testing.T) {
	epoch := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	v := rtpClock{base: 0xffffff00}
	a := rtpClock{base: 50000}
	pts := 3*time.Second + 250*time.Millisecond
	v.record(1200, pts-50*time.Millisecond)
	a.record(100, pts)
	vr := v.report(1, epoch, epoch.Add(pts), 90000)
	ar := a.report(2, epoch, epoch.Add(pts), 48000)
	if vr.NTPTime != ar.NTPTime || vr.RTPTime-v.base != 292500 || ar.RTPTime-a.base != 156000 {
		t.Fatalf("clock mismatch: %+v %+v", vr, ar)
	}
	if vr.PacketCount != 1 || vr.OctetCount != 1200 {
		t.Fatal(vr)
	}
}
