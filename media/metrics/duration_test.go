package metrics

import (
	"sync"
	"testing"
	"time"
)

func TestHistogram(t *testing.T) {
	var h Histogram
	if h.Snapshot() != (Snapshot{}) {
		t.Fatal("empty")
	}
	var wg sync.WaitGroup
	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); h.Observe(3 * time.Millisecond) }()
	}
	wg.Wait()
	h.Observe(time.Second)
	s := h.Snapshot()
	if s.Count != 101 || s.MeanMicros != 12871 || s.P95Micros != 4000 || s.MaxMicros != 1000000 {
		t.Fatal(s)
	}
}
