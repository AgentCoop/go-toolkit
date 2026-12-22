package uid

import (
	"errors"
	"math/rand/v2"
	"sync/atomic"

	"go-toolkit/lang/funcopt"
)

// Unsigned permits unsigned integers and their named derivatives.
type Unsigned interface {
	~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr
}

type CounterType interface{ Unsigned }
type PoolType interface{ Unsigned }

var ErrInvalidRange = errors.New("uid: invalid nonzero ID range")
var ErrCounterExhausted = errors.New("uid: counter exhausted")

// Counter is the minimal interface for a wrapping ID sequence.
type Counter[T CounterType] interface {
	Next() T
	Value() T
}

// CounterOptions configures the initial value and inclusive nonzero range.
type CounterOptions struct {
	min, max, initial      uint64
	ranged, seeded, random bool
}

func (CounterOptions) WithRange(min, max uint64) funcopt.Option[CounterOptions] {
	return func(o *CounterOptions) { o.min, o.max, o.ranged = min, max, true }
}

// WithInitialValue sets the last issued value (zero means not started).
func (CounterOptions) WithInitialValue(value uint64) funcopt.Option[CounterOptions] {
	return func(o *CounterOptions) { o.initial, o.seeded, o.random = value, true, false }
}

// WithRandSeed selects a uniformly random initial value within the range.
func (CounterOptions) WithRandSeed() funcopt.Option[CounterOptions] {
	return func(o *CounterOptions) { o.random, o.seeded = true, false }
}

// Sequence is a concurrent-safe counter. Do not copy it after construction.
// Next wraps; use TryNext for an exhaustion-aware, non-wrapping sequence.
type Sequence[T CounterType] struct {
	value              atomic.Uint64
	min, max, capacity uint64
}

// NewCounter creates a counter and panics for invalid options.
func NewCounter[T CounterType](opts ...funcopt.Option[CounterOptions]) *Sequence[T] {
	c, err := NewCounterChecked[T](opts...)
	if err != nil {
		panic(err)
	}
	return c
}

// NewCounterChecked creates a counter, returning errors for invalid options.
func NewCounterChecked[T CounterType](opts ...funcopt.Option[CounterOptions]) (*Sequence[T], error) {
	var o CounterOptions
	funcopt.Apply(&o, opts...)
	if !o.ranged {
		o.min, o.max = 1, uint64(^T(0))
	}
	if o.min == 0 || o.min > o.max || o.max > uint64(^T(0)) {
		return nil, ErrInvalidRange
	}
	if o.seeded && o.initial != 0 && (o.initial < o.min || o.initial > o.max) {
		return nil, ErrInvalidRange
	}
	c := &Sequence[T]{min: o.min, max: o.max, capacity: o.max - o.min + 1}
	if o.random {
		c.value.Store(o.min + rand.Uint64N(c.capacity))
	} else {
		c.value.Store(o.initial)
	}
	return c, nil
}

// Value returns zero before the first issuance unless explicitly seeded.
func (c *Sequence[T]) Value() T { return T(c.value.Load()) }

// Next increments atomically and wraps to the configured minimum.
func (c *Sequence[T]) Next() T {
	for {
		old := c.value.Load()
		next := c.min
		if old != 0 && old < c.max {
			next = old + 1
		}
		if c.value.CompareAndSwap(old, next) {
			return T(next)
		}
	}
}

// Advance atomically consumes steps values and returns the last one.
// It handles even a full uint64 range without arithmetic overflow.
func (c *Sequence[T]) Advance(steps uint64) T {
	if steps == 0 {
		return c.Value()
	}
	for {
		old := c.value.Load()
		var next uint64
		if old == 0 {
			next = c.min + (steps-1)%c.capacity
		} else {
			offset, delta := old-c.min, steps%c.capacity
			if delta >= c.capacity-offset {
				offset = delta - (c.capacity - offset)
			} else {
				offset += delta
			}
			next = c.min + offset
		}
		if c.value.CompareAndSwap(old, next) {
			return T(next)
		}
	}
}

// TryNext increments without wrapping, returning ErrCounterExhausted at max.
func (c *Sequence[T]) TryNext() (T, error) { return c.TryAdvance(1) }

// TryAdvance consumes steps without wrapping, or leaves the counter unchanged.
func (c *Sequence[T]) TryAdvance(steps uint64) (T, error) {
	if steps == 0 {
		return c.Value(), nil
	}
	for {
		old := c.value.Load()
		var next uint64
		if old == 0 {
			if steps > c.capacity {
				return 0, ErrCounterExhausted
			}
			next = c.min + (steps - 1)
		} else {
			if steps > c.max-old {
				return 0, ErrCounterExhausted
			}
			next = old + steps
		}
		if c.value.CompareAndSwap(old, next) {
			return T(next), nil
		}
	}
}
