// Package metrics provides bounded, concurrency-safe media latency measurements.
package metrics

import (
	"sync"
	"time"
)

// Histogram uses fixed microsecond bucket upper bounds. The final bucket
// holds all larger observations; its quantile is reported as the observed max.
var bounds = [...]uint64{100, 250, 500, 1000, 2000, 4000, 8000, 16000, 33000, 66000, 125000, 250000, 500000, 1000000, 2000000}

type Histogram struct {
	mu                sync.Mutex
	count, total, max uint64
	bins              [16]uint64
}
type Snapshot struct {
	Count      uint64
	MeanMicros uint64
	P95Micros  uint64
	MaxMicros  uint64
}

func (h *Histogram) Observe(d time.Duration) {
	if d < 0 {
		return
	}
	us := uint64(d / time.Microsecond)
	h.mu.Lock()
	defer h.mu.Unlock()
	h.count++
	h.total += us
	h.max = max(h.max, us)
	i := 0
	for i < len(bounds) && us > bounds[i] {
		i++
	}
	h.bins[i]++
}
func (h *Histogram) Snapshot() Snapshot {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.count == 0 {
		return Snapshot{}
	}
	target := h.count - h.count/20
	var cumulative uint64
	p := h.max
	for i, v := range h.bins {
		cumulative += v
		if cumulative >= target {
			if i < len(bounds) {
				p = min(bounds[i], h.max)
			}
			break
		}
	}
	return Snapshot{h.count, h.total / h.count, p, h.max}
}
