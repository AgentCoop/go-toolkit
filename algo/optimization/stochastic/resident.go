package stochastic

import (
	"context"
	"errors"
	"go-toolkit/algo/internal/resident"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

// Resident owns optimizer history and scratch on one opened compute device.
// Step is synchronous, with candidate computation enqueued on a private
// stream. Only compact finite-status flags are read back. Parameter and
// gradient views must be on that device; the caller owns them and must
// order accesses on other streams. Not concurrency-safe.
type Resident struct {
	n                int
	c                Config
	steps            uint64
	w                *resident.Workspace
	stream           *compute.Stream
	buf              buffers[view.Vector[float64]]
	ones             view.Vector[float64]
	flags            view.Vector[int64]
	closed           bool
	broken, closeErr error
}

func NewResident(ctx context.Context, e *compute.Execution, n int, c Config) (result *Resident, err error) {
	if err = ctxErr(ctx); err != nil {
		return nil, err
	}
	c, err = validate(n, c)
	if err != nil {
		return nil, err
	}
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	o := &Resident{n: n, c: c, w: w}
	defer func() {
		if err != nil {
			err = errors.Join(err, o.Close())
		}
	}()
	o.stream, err = e.NewStream(ctx)
	if err != nil {
		return nil, err
	}
	alloc := func(vs ...*view.Vector[float64]) error {
		for _, v := range vs {
			p, err := resident.Alloc[float64](ctx, w, n)
			if err != nil {
				return err
			}
			*v = p
		}
		return nil
	}
	if err = alloc(&o.buf.next); err != nil {
		return nil, err
	}
	if hasFirst(c) {
		if err = alloc(&o.buf.m, &o.buf.mn); err != nil {
			return nil, err
		}
	}
	if hasSecond(c) {
		if err = alloc(&o.buf.v, &o.buf.vn, &o.ones); err != nil {
			return nil, err
		}
	}
	if hasSecond(c) || c.Nesterov {
		if err = alloc(&o.buf.tmp); err != nil {
			return nil, err
		}
	}
	if c.Kind == Adam {
		if err = alloc(&o.buf.tmp2); err != nil {
			return nil, err
		}
	}
	o.flags, err = resident.Alloc[int64](ctx, w, 5)
	if err != nil {
		return nil, err
	}
	if o.ones.Valid() {
		if err = vector.Float64().FillAsync(ctx, o.stream, o.ones, 1); err != nil {
			return nil, err
		}
	}
	if err = o.Reset(ctx); err != nil {
		return nil, err
	}
	return o, nil
}

func (o *Resident) check(ctx context.Context) error {
	if o == nil || o.closed || o.w == nil {
		return ErrClosed
	}
	if o.broken != nil {
		return o.broken
	}
	return ctxErr(ctx)
}
func (o *Resident) fail(err error) error {
	if err != nil {
		o.broken = err
	}
	return err
}
func (o *Resident) Steps() uint64 {
	if o == nil {
		return 0
	}
	return o.steps
}

func (o *Resident) Close() error {
	if o == nil {
		return nil
	}
	if o.closed {
		return o.closeErr
	}
	o.closed = true
	if o.stream != nil {
		o.closeErr = o.stream.Close()
	}
	if o.w != nil {
		o.closeErr = errors.Join(o.closeErr, o.w.Close())
	}
	o.buf = buffers[view.Vector[float64]]{}
	o.ones = view.Vector[float64]{}
	o.flags = view.Vector[int64]{}
	return o.closeErr
}

func (o *Resident) Reset(ctx context.Context) error {
	if err := o.check(ctx); err != nil {
		return err
	}
	for _, v := range []view.Vector[float64]{o.buf.m, o.buf.v} {
		if v.Valid() {
			if err := vector.Float64().FillAsync(ctx, o.stream, v, 0); err != nil {
				return o.fail(err)
			}
		}
	}
	if err := o.stream.Synchronize(ctx); err != nil {
		return o.fail(err)
	}
	o.steps = 0
	return nil
}

func (o *Resident) State(ctx context.Context) (State, error) {
	if err := o.check(ctx); err != nil {
		return State{}, err
	}
	s := State{Steps: o.steps}
	var err error
	if o.buf.m.Valid() {
		s.FirstMoment, err = resident.Download(ctx, o.w, o.buf.m)
		if err != nil {
			return State{}, err
		}
	}
	if o.buf.v.Valid() {
		s.SecondMoment, err = resident.Download(ctx, o.w, o.buf.v)
		if err != nil {
			return State{}, err
		}
	}
	return s, nil
}

// Step computes candidate parameters/history, checks finiteness on device,
// then commits parameters and swaps moment buffers. Nonfinite candidates
// leave both parameters and history unchanged. Backend errors during commit
// may have partially modified the parameters; the optimizer is then unusable.
func (o *Resident) Step(ctx context.Context, p, g view.Vector[float64]) error {
	if o == nil {
		return ErrClosed
	}
	return o.StepWithLearningRate(ctx, p, g, o.c.LearningRate)
}

// StepWithLearningRate performs an update with an explicit positive rate,
// preserving the optimizer configuration and checkpointable moment history.
func (o *Resident) StepWithLearningRate(ctx context.Context, p, g view.Vector[float64], rate float64) error {
	if err := o.check(ctx); err != nil {
		return err
	}
	if o.steps == math.MaxUint64 {
		return ErrStepLimit
	}
	if err := p.ValidateFor(o.w.Exec); err != nil {
		return err
	}
	if err := g.ValidateFor(o.w.Exec); err != nil {
		return err
	}
	if p.Len() != o.n || g.Len() != o.n || p.MaySelfOverlap() {
		return ErrDimension
	}
	if !finite(rate) || rate <= 0 || rate*o.c.WeightDecay > 1 {
		return ErrOption
	}
	c := o.c
	c.LearningRate = rate
	if err := update(deviceOps{ctx, o.stream, o.ones}, c, o.steps+1, p, g, &o.buf); err != nil {
		return o.fail(err)
	}
	status := 0
	for _, v := range []view.Vector[float64]{p, g, o.buf.next, o.buf.mn, o.buf.vn} {
		if !v.Valid() {
			continue
		}
		d, err := o.flags.Slice(status, status+1)
		if err != nil {
			return o.fail(err)
		}
		if err = reduction.Float64().AllFiniteAsync(ctx, o.stream, d, v); err != nil {
			return o.fail(err)
		}
		status++
	}
	if err := o.stream.Synchronize(ctx); err != nil {
		return o.fail(err)
	}
	flags, err := o.flags.Slice(0, status)
	if err != nil {
		return o.fail(err)
	}
	result, err := resident.Download(ctx, o.w, flags)
	if err != nil {
		return o.fail(err)
	}
	for _, v := range result {
		if v != 1 {
			return ErrNonFinite
		}
	}
	if err = ctx.Err(); err != nil {
		return err
	}
	// After admitting the final write, complete it even if the caller cancels.
	commit := context.WithoutCancel(ctx)
	if err = vector.Float64().CopyAsync(commit, o.stream, p, o.buf.next); err != nil {
		return o.fail(err)
	}
	if err = o.stream.Synchronize(commit); err != nil {
		return o.fail(err)
	}
	o.buf.commit()
	o.steps++
	return nil
}

type deviceOps struct {
	ctx  context.Context
	s    *compute.Stream
	ones view.Vector[float64]
}

func (o deviceOps) copy(d, x view.Vector[float64]) error {
	return vector.Float64().CopyAsync(o.ctx, o.s, d, x)
}
func (o deviceOps) scale(d view.Vector[float64], a float64) error {
	return vector.Float64().ScaleAsync(o.ctx, o.s, d, a)
}
func (o deviceOps) axpby(d, x view.Vector[float64], a, b float64) error {
	return vector.Float64().AXPBYAsync(o.ctx, o.s, d, x, a, b)
}
func (o deviceOps) square(d, x view.Vector[float64]) error {
	return elementwise.Float64().SquareAsync(o.ctx, o.s, d, x)
}
func (o deviceOps) sqrt(d, x view.Vector[float64]) error {
	return elementwise.Float64().SqrtAsync(o.ctx, o.s, d, x)
}
func (o deviceOps) addScalar(d view.Vector[float64], a float64) error {
	return vector.Float64().AXPYAsync(o.ctx, o.s, d, o.ones, a)
}
func (o deviceOps) div(d, x, y view.Vector[float64]) error {
	return elementwise.Float64().DivAsync(o.ctx, o.s, d, x, y)
}
