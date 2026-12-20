// Package stochastic implements first-order stateful optimizer updates for
// arbitrary differentiable objectives, independent of model types.
package stochastic

import (
	"context"
	"errors"
	"math"
	"slices"
)

var (
	ErrDimension = errors.New("stochastic: invalid dimensions")
	ErrOption    = errors.New("stochastic: invalid option")
	ErrContext   = errors.New("stochastic: nil context")
	ErrNonFinite = errors.New("stochastic: nonfinite input or update")
	ErrClosed    = errors.New("stochastic: optimizer closed")
	ErrStepLimit = errors.New("stochastic: step counter exhausted")
)

type Kind uint8

const (
	SGD Kind = iota
	Momentum
	AdaGrad
	RMSProp
	Adam
)

// Config uses zero-valued hyperparameters as defaults: learning rate .01
// for SGD/Momentum/AdaGrad and .001 for RMSProp/Adam, Beta1=.9,
// Beta2=.99 for RMSProp or .999 for Adam, Epsilon=1e-8.
// WeightDecay is decoupled (p <- (1-lr*decay)*p before the gradient
// update; this gives AdamW when Kind=Adam). Nesterov applies to Momentum.
type Config struct {
	Kind                                             Kind
	LearningRate, Beta1, Beta2, Epsilon, WeightDecay float64
	Nesterov                                         bool
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }
func validate(n int, c Config) (Config, error) {
	if n < 1 || n > math.MaxInt/8 {
		return c, ErrDimension
	}
	if c.Kind > Adam {
		return c, ErrOption
	}
	if c.LearningRate == 0 {
		c.LearningRate = .01
		if c.Kind == RMSProp || c.Kind == Adam {
			c.LearningRate = .001
		}
	}
	if c.Beta1 == 0 {
		c.Beta1 = .9
	}
	if c.Beta2 == 0 {
		c.Beta2 = .999
		if c.Kind == RMSProp {
			c.Beta2 = .99
		}
	}
	if c.Epsilon == 0 {
		c.Epsilon = 1e-8
	}
	if !finite(c.LearningRate) || c.LearningRate <= 0 || !(c.Beta1 > 0 && c.Beta1 < 1) || !(c.Beta2 > 0 && c.Beta2 < 1) || !finite(c.Epsilon) || c.Epsilon <= 0 || !finite(c.WeightDecay) || c.WeightDecay < 0 || c.LearningRate*c.WeightDecay > 1 || c.Nesterov && c.Kind != Momentum {
		return c, ErrOption
	}
	return c, nil
}
func ctxErr(ctx context.Context) error {
	if ctx == nil {
		return ErrContext
	}
	return ctx.Err()
}
func allFinite(x []float64) bool {
	for _, v := range x {
		if !finite(v) {
			return false
		}
	}
	return true
}
func hasFirst(c Config) bool  { return c.Kind == Momentum || c.Kind == Adam }
func hasSecond(c Config) bool { return c.Kind == AdaGrad || c.Kind == RMSProp || c.Kind == Adam }

// State is a detached snapshot of optimizer history (not parameters).
// FirstMoment is the velocity for Momentum and first moment for Adam;
// SecondMoment is the cumulative/running squared-gradient accumulator.
type State struct {
	Steps                     uint64
	FirstMoment, SecondMoment []float64
}

// Optimizer owns fixed-length native float64 state and reusable scratch.
// It must not be copied or used concurrently after construction.
type Optimizer struct {
	n     int
	c     Config
	steps uint64
	buf   buffers[[]float64]
}

func New(n int, c Config) (*Optimizer, error) {
	c, err := validate(n, c)
	if err != nil {
		return nil, err
	}
	b := buffers[[]float64]{next: make([]float64, n)}
	if hasFirst(c) {
		b.m = make([]float64, n)
		b.mn = make([]float64, n)
	}
	if hasSecond(c) {
		b.v = make([]float64, n)
		b.vn = make([]float64, n)
	}
	if hasSecond(c) || c.Nesterov {
		b.tmp = make([]float64, n)
	}
	if c.Kind == Adam {
		b.tmp2 = make([]float64, n)
	}
	return &Optimizer{n: n, c: c, buf: b}, nil
}

func (o *Optimizer) Steps() uint64 {
	if o == nil {
		return 0
	}
	return o.steps
}
func (o *Optimizer) State() State {
	if o == nil {
		return State{}
	}
	return State{o.steps, slices.Clone(o.buf.m), slices.Clone(o.buf.v)}
}
func (o *Optimizer) Reset() {
	if o != nil {
		clear(o.buf.m)
		clear(o.buf.v)
		o.steps = 0
	}
}

// Step consumes one gradient for the given parameters. The gradient is
// assumed already averaged/scaled as desired by the objective. Parameter
// and gradient slices may alias: all reads finish before the parameter
// commit. Nonfinite candidates, invalid input and cancellation leave
// parameters and optimizer history unchanged.
func (o *Optimizer) Step(ctx context.Context, p, g []float64) error {
	if err := ctxErr(ctx); err != nil {
		return err
	}
	if o == nil || o.n == 0 || len(p) != o.n || len(g) != o.n {
		return ErrDimension
	}
	if o.steps == math.MaxUint64 {
		return ErrStepLimit
	}
	if !allFinite(p) || !allFinite(g) {
		return ErrNonFinite
	}
	if err := update(hostOps{}, o.c, o.steps+1, p, g, &o.buf); err != nil {
		return err
	}
	if !allFinite(o.buf.next) || !allFinite(o.buf.mn) || !allFinite(o.buf.vn) {
		return ErrNonFinite
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	copy(p, o.buf.next)
	o.buf.commit()
	o.steps++
	return nil
}

// An internal algebra contract shares exactly the same recurrence and
// bias correction between host and resident implementations.
type operations[V any] interface {
	copy(V, V) error
	scale(V, float64) error
	axpby(V, V, float64, float64) error
	square(V, V) error
	sqrt(V, V) error
	addScalar(V, float64) error
	div(V, V, V) error
}
type buffers[V any] struct{ next, m, mn, v, vn, tmp, tmp2 V }

func (b *buffers[V]) commit() { b.m, b.mn = b.mn, b.m; b.v, b.vn = b.vn, b.v }

func update[V any](o operations[V], c Config, step uint64, p, g V, b *buffers[V]) error {
	if err := o.copy(b.next, p); err != nil {
		return err
	}
	if c.WeightDecay != 0 {
		if err := o.scale(b.next, 1-c.LearningRate*c.WeightDecay); err != nil {
			return err
		}
	}
	switch c.Kind {
	case SGD:
		return o.axpby(b.next, g, -c.LearningRate, 1)
	case Momentum:
		if err := o.copy(b.mn, b.m); err != nil {
			return err
		}
		if err := o.axpby(b.mn, g, 1, c.Beta1); err != nil {
			return err
		}
		if c.Nesterov {
			if err := o.copy(b.tmp, g); err != nil {
				return err
			}
			if err := o.axpby(b.tmp, b.mn, c.Beta1, 1); err != nil {
				return err
			}
			return o.axpby(b.next, b.tmp, -c.LearningRate, 1)
		}
		return o.axpby(b.next, b.mn, -c.LearningRate, 1)
	case AdaGrad, RMSProp, Adam:
		if err := o.square(b.tmp, g); err != nil {
			return err
		}
		if err := o.copy(b.vn, b.v); err != nil {
			return err
		}
		a, beta := 1.0, 1.0
		if c.Kind != AdaGrad {
			a, beta = 1-c.Beta2, c.Beta2
		}
		if err := o.axpby(b.vn, b.tmp, a, beta); err != nil {
			return err
		}
		if err := o.copy(b.tmp, b.vn); err != nil {
			return err
		}
		if c.Kind == Adam {
			if err := o.copy(b.mn, b.m); err != nil {
				return err
			}
			if err := o.axpby(b.mn, g, 1-c.Beta1, c.Beta1); err != nil {
				return err
			}
			// expm1 avoids subtracting two nearly equal numbers for beta near 1.
			correctionV := -math.Expm1(float64(step) * math.Log(c.Beta2))
			correctionM := -math.Expm1(float64(step) * math.Log(c.Beta1))
			if err := o.scale(b.tmp, 1/correctionV); err != nil {
				return err
			}
			if err := o.copy(b.tmp2, b.mn); err != nil {
				return err
			}
			if err := o.scale(b.tmp2, 1/correctionM); err != nil {
				return err
			}
		}
		if err := o.sqrt(b.tmp, b.tmp); err != nil {
			return err
		}
		if err := o.addScalar(b.tmp, c.Epsilon); err != nil {
			return err
		}
		if c.Kind == Adam {
			if err := o.div(b.tmp, b.tmp2, b.tmp); err != nil {
				return err
			}
		} else {
			if err := o.div(b.tmp, g, b.tmp); err != nil {
				return err
			}
		}
		return o.axpby(b.next, b.tmp, -c.LearningRate, 1)
	}
	return ErrOption
}

type hostOps struct{}

func (hostOps) copy(d, x []float64) error { copy(d, x); return nil }
func (hostOps) scale(d []float64, a float64) error {
	for i := range d {
		d[i] *= a
	}
	return nil
}
func (hostOps) axpby(d, x []float64, a, b float64) error {
	for i, v := range x {
		d[i] = a*v + b*d[i]
	}
	return nil
}
func (hostOps) square(d, x []float64) error {
	for i, v := range x {
		d[i] = v * v
	}
	return nil
}
func (hostOps) sqrt(d, x []float64) error {
	for i, v := range x {
		d[i] = math.Sqrt(v)
	}
	return nil
}
func (hostOps) addScalar(d []float64, a float64) error {
	for i := range d {
		d[i] += a
	}
	return nil
}
func (hostOps) div(d, x, y []float64) error {
	for i, v := range x {
		d[i] = v / y[i]
	}
	return nil
}
