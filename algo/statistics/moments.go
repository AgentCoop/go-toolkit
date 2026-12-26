// Package statistics provides reusable statistical accumulators.
package statistics

import (
	"errors"
	"math"
)

var ErrInvalid = errors.New("statistics: invalid or nonfinite moments")

// MomentState is the complete mergeable sufficient state of univariate
// observations. M2 is the sum of squared deviations from Mean.
type MomentState struct {
	Count              uint64
	Mean, M2, Min, Max float64
}
type Moments struct{ s MomentState }

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
func RestoreMoments(s MomentState) (Moments, error) {
	if s.Count == 0 {
		if s != (MomentState{}) {
			return Moments{}, ErrInvalid
		}
		return Moments{}, nil
	}
	if !finite(s.Mean) || !finite(s.M2) || !finite(s.Min) || !finite(s.Max) || s.M2 < 0 || s.Min > s.Max || s.Mean < s.Min || s.Mean > s.Max || (s.Count == 1 && s.Min != s.Max || s.Min == s.Max && s.M2 != 0) {
		return Moments{}, ErrInvalid
	}
	return Moments{s}, nil
}
func (m Moments) Snapshot() MomentState { return m.s }
func (m Moments) Count() uint64         { return m.s.Count }
func (m Moments) Mean() float64         { return m.s.Mean }
func (m Moments) PopulationVariance() float64 {
	if m.s.Count == 0 {
		return math.NaN()
	}
	return m.s.M2 / float64(m.s.Count)
}
func (m Moments) SampleVariance() float64 {
	if m.s.Count < 2 {
		return math.NaN()
	}
	return m.s.M2 / float64(m.s.Count-1)
}

// Add applies a Welford update. The zero value is empty. Failed updates
// (including overflow) leave the accumulator unchanged.
func (m *Moments) Add(x float64) error {
	if m == nil || !finite(x) || m.s.Count == math.MaxUint64 {
		return ErrInvalid
	}
	if m.s.Count == 0 {
		m.s = MomentState{1, x, 0, x, x}
		return nil
	}
	s := m.s
	n := s.Count + 1
	delta := x - s.Mean
	mean := s.Mean + delta/float64(n)
	// Clamp roundoff to the range of observations.
	lo, hi := min(x, s.Min), max(x, s.Max)
	mean = max(lo, min(hi, mean))
	v := math.FMA(delta, x-mean, s.M2)
	if !finite(mean) || !finite(v) || v < 0 {
		return ErrInvalid
	}
	m.s = MomentState{n, mean, v, lo, hi}
	return nil
}

// Merge applies Chan's parallel variance formula; it retains no samples.
func (m *Moments) Merge(other Moments) error {
	if m == nil {
		return ErrInvalid
	}
	a, b := m.s, other.s
	if b.Count == 0 {
		return nil
	}
	if a.Count == 0 {
		m.s = b
		return nil
	}
	if math.MaxUint64-a.Count < b.Count {
		return ErrInvalid
	}
	n := a.Count + b.Count
	wa, wb := float64(a.Count)/float64(n), float64(b.Count)/float64(n)
	delta := b.Mean - a.Mean
	mean := a.Mean + delta*wb
	if !finite(mean) {
		mean = wa*a.Mean + wb*b.Mean
	}
	lo, hi := min(a.Min, b.Min), max(a.Max, b.Max)
	mean = max(lo, min(hi, mean))
	d := delta * math.Sqrt(float64(a.Count)*wb)
	v := a.M2 + b.M2 + d*d
	if !finite(mean) || !finite(v) || v < 0 {
		return ErrInvalid
	}
	m.s = MomentState{n, mean, v, lo, hi}
	return nil
}
