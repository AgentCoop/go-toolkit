package training

import (
	"go-toolkit/algo/learning"
	"math"
)

type ScheduleKind uint8

const (
	ConstantRate ScheduleKind = iota
	WarmupCosine
	StepDecay
)

// Schedule is a serializable learning-rate policy indexed by the number of
// completed optimizer updates, not microbatches. MinFactor defaults to .1;
// warmup starts at base/WarmupSteps and reaches base on its final update.
type Schedule struct {
	Kind                              ScheduleKind
	WarmupSteps, TotalSteps, StepSize uint64
	MinFactor, Gamma                  float64
}

func (s Schedule) canonical() (Schedule, error) {
	switch s.Kind {
	case ConstantRate:
	case WarmupCosine:
		if s.MinFactor == 0 {
			s.MinFactor = .1
		}
		if s.TotalSteps == 0 || s.WarmupSteps >= s.TotalSteps || !(s.MinFactor > 0 && s.MinFactor <= 1) {
			return s, learning.ErrInvalidOption
		}
	case StepDecay:
		if s.StepSize == 0 || !(s.Gamma > 0 && s.Gamma <= 1) {
			return s, learning.ErrInvalidOption
		}
	default:
		return s, learning.ErrInvalidOption
	}
	return s, nil
}
func (s Schedule) Rate(base float64, completed uint64) (float64, error) {
	s, e := s.canonical()
	if e != nil {
		return 0, e
	}
	if !(base > 0) || math.IsInf(base, 0) {
		return 0, learning.ErrInvalidOption
	}
	r := base
	switch s.Kind {
	case WarmupCosine:
		if completed < s.WarmupSteps {
			r = base * float64(completed+1) / float64(s.WarmupSteps)
		} else {
			p := math.Min(1, float64(completed-s.WarmupSteps)/float64(s.TotalSteps-s.WarmupSteps))
			r = base * (s.MinFactor + (1-s.MinFactor)*.5*(1+math.Cos(math.Pi*p)))
		}
	case StepDecay:
		r = base * math.Pow(s.Gamma, float64(completed/s.StepSize))
	}
	if !(r > 0) || math.IsInf(r, 0) {
		return 0, learning.ErrInvalidOption
	}
	return r, nil
}
