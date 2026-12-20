package stochastic

// Config returns the normalized options used by this optimizer.
func (o *Optimizer) Config() Config {
	if o == nil {
		return Config{}
	}
	return o.c
}
func (o *Resident) Config() Config {
	if o == nil {
		return Config{}
	}
	return o.c
}

func validateState(n int, c Config, s State) error {
	m, v := 0, 0
	if hasFirst(c) {
		m = n
	}
	if hasSecond(c) {
		v = n
	}
	if len(s.FirstMoment) != m || len(s.SecondMoment) != v {
		return ErrDimension
	}
	if !allFinite(s.FirstMoment) || !allFinite(s.SecondMoment) {
		return ErrNonFinite
	}
	for _, x := range s.SecondMoment {
		if x < 0 {
			return ErrOption
		}
	}
	if s.Steps == 0 {
		for _, x := range s.FirstMoment {
			if x != 0 {
				return ErrOption
			}
		}
		for _, x := range s.SecondMoment {
			if x != 0 {
				return ErrOption
			}
		}
	}
	return nil
}

// ValidateState checks history compatibility without modifying the optimizer.
func (o *Optimizer) ValidateState(s State) error {
	if o == nil || o.n == 0 {
		return ErrDimension
	}
	return validateState(o.n, o.c, s)
}
func (o *Resident) ValidateState(s State) error {
	if o == nil || o.closed || o.w == nil {
		return ErrClosed
	}
	if o.broken != nil {
		return o.broken
	}
	return validateState(o.n, o.c, s)
}

// Restore replaces history from a detached snapshot. The caller must
// restore matching parameters separately and ensure configurations match.
func (o *Optimizer) Restore(s State) error {
	if err := o.ValidateState(s); err != nil {
		return err
	}
	copy(o.buf.m, s.FirstMoment)
	copy(o.buf.v, s.SecondMoment)
	o.steps = s.Steps
	return nil
}
