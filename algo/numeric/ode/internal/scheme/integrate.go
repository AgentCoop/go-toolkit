package scheme

import (
	"context"
	"fmt"
	"math"

	"go-toolkit/algo/numeric/timestepping"
)

// Integrate owns the time grid and adaptive acceptance policy. Storage
// implementations prepare one candidate per attempt and publish it only
// when accept is invoked. accept may report an observer error after commit.
func Integrate(ctx context.Context, start, end float64, o Options, s Spec, stats *Stats, attempt func(t, target, lastH float64) (float64, error), accept func(target float64) error) error {
	if start == end {
		return nil
	}
	span := math.Abs(end - start)
	direction := math.Copysign(1, end-start)
	if o.MaxStep == 0 {
		o.MaxStep = span
	}
	h := o.Step
	if h == 0 {
		h = max(span/100, math.Abs(math.Nextafter(start, end)-start))
	}
	h = min(o.MaxStep, max(h, o.MinStep))
	power := s.Order + 1
	if s.Table != nil && len(s.Table.Low) > 0 {
		power = s.Order
	}
	t, lastH := start, 0.0
	for t != end {
		if err := ctx.Err(); err != nil {
			return err
		}
		if stats.Attempts >= o.MaxSteps {
			return ErrMaxSteps
		}
		remaining := math.Abs(end - t)
		target := end
		if h < remaining {
			target = t + direction*h
			if direction*(end-target) < 0 {
				target = end
			}
		}
		actual := math.Abs(target - t)
		if actual == 0 || !Finite(target) {
			return ErrStepUnderflow
		}
		stats.Attempts++
		q, err := attempt(t, target, lastH)
		if err == nil {
			err = ctx.Err()
		}
		if err != nil && (!o.Adaptive || !CanRetry(err)) {
			return fmt.Errorf("ode step at t=%g: %w", t, err)
		}
		if err != nil {
			q = math.Inf(1)
		}
		if o.Adaptive && !(q <= 1) {
			stats.Rejected++
			smaller := max(o.MinStep, actual*timestepping.Factor(q, power, false))
			if smaller >= actual || smaller == 0 || t+direction*smaller == t || t+direction*smaller == target {
				if err != nil {
					return fmt.Errorf("%w at t=%g: %w", ErrStepUnderflow, t, err)
				}
				return fmt.Errorf("%w at t=%g (normalized error %g)", ErrStepUnderflow, t, q)
			}
			h = smaller
			continue
		}
		t = target
		lastH = actual
		stats.Accepted++
		if err := accept(target); err != nil {
			return err
		}
		if o.Adaptive {
			h = min(o.MaxStep, max(o.MinStep, actual*timestepping.Factor(q, power, true)))
		}
	}
	return nil
}

// Configure resolves the default method and validates the common options.
func Configure(o *Options, n int) (Spec, error) {
	if n < 1 {
		return Spec{}, ErrInvalidProblem
	}
	if o.Method == "" {
		if o.Adaptive {
			o.Method = RK45
		} else {
			o.Method = RK4
		}
	}
	s, ok := Lookup(o.Method)
	if !ok || o.Adaptive && o.Method == BDF2 {
		return Spec{}, ErrInvalidOptions
	}
	if s.Table == nil && n > math.MaxInt/n {
		return Spec{}, ErrInvalidProblem
	}
	if err := NormalizeOptions(o, n); err != nil {
		return Spec{}, err
	}
	return s, nil
}
