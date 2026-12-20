// Package accelerated records dense float64 computations and differentiates
// them on a caller-selected compute CPU/CUDA device via typed operations.
package accelerated

import (
	"context"
	"errors"
	"math"

	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/algo/numeric/differentiation/autodiff/rule"
	dag "go-toolkit/algo/numeric/differentiation/autodiff/tape"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Tensor identifies a scalar (1x1), vector or row-major rank-two matrix.
type Tensor struct {
	id         dag.ID
	rows, cols int
}

func (t Tensor) Rows() int { return t.rows }
func (t Tensor) Cols() int { return t.cols }

type operation uint8

const (
	leaf operation = iota
	unary
	binary
	scale
	sum
	mean
	matmul
	transpose
	addBias
	sumRows
	addScalar
	logSoftmax
)

type record struct {
	value, grad       view.Vector[float64]
	rows, cols        int
	active, gradValid bool
	op                operation
	u                 rule.Unary
	b                 rule.Binary
	p                 float64
}

// Tape owns a private ordered stream, intermediate values and gradients.
// It is not concurrency-safe. Forward methods enqueue work; Backward/VJP
// synchronize once and publish gradients only after successful validation.
// Call Close to drain work and release storage, even after errors.
type Tape struct {
	w                *resident.Workspace
	stream           *compute.Stream
	graph            dag.Tape[*record]
	temps            map[[2]int]view.Vector[float64]
	ones             map[int]view.Vector[float64]
	gradients        []*record
	flags            view.Vector[int64]
	ready, closed    bool
	broken, closeErr error
}

var vo = vector.Float64()
var eo = elementwise.Float64()
var lo = linalg.Float64()
var ro = reduction.Float64()

func New(ctx context.Context, e *compute.Execution) (*Tape, error) {
	if ctx == nil {
		return nil, autodiff.ErrContext
	}
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	s, err := e.NewStream(ctx)
	if err != nil {
		return nil, errors.Join(err, w.Close())
	}
	return &Tape{w: w, stream: s, temps: make(map[[2]int]view.Vector[float64]), ones: make(map[int]view.Vector[float64])}, nil
}

func (t *Tape) Close() error {
	if t == nil {
		return nil
	}
	if t.closed {
		return t.closeErr
	}
	t.closed = true
	if t.stream != nil {
		t.closeErr = t.stream.Close()
	}
	if t.w != nil {
		t.closeErr = errors.Join(t.closeErr, t.w.Close())
	}
	t.graph.Reset()
	t.temps = nil
	t.ones = nil
	t.gradients = nil
	t.flags = view.Vector[int64]{}
	return t.closeErr
}

func (t *Tape) check(ctx context.Context) error {
	if t == nil || t.closed || t.w == nil {
		return autodiff.ErrClosed
	}
	if t.broken != nil {
		return t.broken
	}
	if ctx == nil {
		return autodiff.ErrContext
	}
	return ctx.Err()
}
func (t *Tape) fail(err error) error {
	if err != nil {
		t.broken = err
		t.ready = false
	}
	return err
}
func shape(rows, cols int) bool {
	return rows > 0 && cols > 0 && rows <= math.MaxInt/cols && rows*cols <= math.MaxInt/8
}

// Execution returns the caller-selected execution while the tape is open.
func (t *Tape) Execution() *compute.Execution {
	if t == nil || t.closed || t.w == nil {
		return nil
	}
	return t.w.Exec
}

// Validate checks an existing tensor without synchronizing the stream.
func (t *Tape) Validate(ctx context.Context, x Tensor) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	_, err := t.get(x)
	return err
}
func (t *Tape) get(v Tensor) (*record, error) { return t.graph.Value(v.id) }
func (t *Tape) makeRecord(ctx context.Context, r *record, parents ...Tensor) (Tensor, error) {
	ids := make([]dag.ID, len(parents))
	for i, p := range parents {
		ids[i] = p.id
	}
	id, err := t.graph.Record(r, ids...)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	t.ready = false
	return Tensor{id, r.rows, r.cols}, nil
}
func (t *Tape) allocate(ctx context.Context, rows, cols int, active bool, op operation) (*record, error) {
	if !shape(rows, cols) {
		return nil, autodiff.ErrDimension
	}
	v, err := resident.Alloc[float64](ctx, t.w, rows*cols)
	if err != nil {
		return nil, t.fail(err)
	}
	return &record{value: v, rows: rows, cols: cols, active: active, op: op}, nil
}
func (t *Tape) temp(ctx context.Context, n, slot int) (view.Vector[float64], error) {
	key := [2]int{n, slot}
	if v, ok := t.temps[key]; ok {
		return v, nil
	}
	v, err := resident.Alloc[float64](ctx, t.w, n)
	if err == nil {
		t.temps[key] = v
	}
	return v, err
}
func (t *Tape) oneVector(ctx context.Context, n int) (view.Vector[float64], error) {
	if v, ok := t.ones[n]; ok {
		return v, nil
	}
	v, err := resident.Alloc[float64](ctx, t.w, n)
	if err != nil {
		return v, err
	}
	if err = vo.FillAsync(ctx, t.stream, v, 1); err != nil {
		return v, err
	}
	t.ones[n] = v
	return v, nil
}
func matrix(v view.Vector[float64], r, c int) view.Matrix[float64] {
	// Shapes and contiguity are checked before recording. If borrowed
	// storage has expired, return an invalid view for typed-op validation
	// instead of panicking on a lifecycle error.
	m, _ := resident.Matrix(v, r, c)
	return m
}

// Input explicitly copies a host row-major slice to tape-owned storage.
// Input with requiresGrad=false is a constant.
func (t *Tape) Input(ctx context.Context, rows, cols int, data []float64, requiresGrad bool) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	if !shape(rows, cols) || len(data) != rows*cols {
		return Tensor{}, autodiff.ErrDimension
	}
	for _, v := range data {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return Tensor{}, autodiff.ErrNonFinite
		}
	}
	r, err := t.allocate(ctx, rows, cols, requiresGrad, leaf)
	if err != nil {
		return Tensor{}, err
	}
	// This is a new allocation and has not been submitted to the stream.
	if err = resident.Write(ctx, t.w, r.value, data); err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r)
}

// Borrow records a contiguous same-device vector without copying. The caller
// must keep storage live and immutable until the tape has finished all uses;
// order previous external writes before calling Borrow.
func (t *Tape) Borrow(ctx context.Context, rows, cols int, v view.Vector[float64], requiresGrad bool) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	if err := v.ValidateFor(t.w.Exec); err != nil {
		return Tensor{}, err
	}
	if !shape(rows, cols) || v.Len() != rows*cols || !v.IsContiguous() {
		return Tensor{}, autodiff.ErrDimension
	}
	return t.makeRecord(ctx, &record{value: v, rows: rows, cols: cols, active: requiresGrad, op: leaf})
}

// Wait drains the forward stream. On a submission/deferred error the tape
// is unusable; Close still drains work and releases allocations.
func (t *Tape) Wait(ctx context.Context) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	return t.fail(t.stream.Synchronize(ctx))
}

// Value returns a borrowed read-only value view after synchronization.
// It remains valid until Close (or the owner of borrowed input frees it).
func (t *Tape) Value(ctx context.Context, x Tensor) (view.Vector[float64], error) {
	if err := t.check(ctx); err != nil {
		return view.Vector[float64]{}, err
	}
	r, err := t.get(x)
	if err != nil {
		return view.Vector[float64]{}, err
	}
	if err = t.Wait(ctx); err != nil {
		return view.Vector[float64]{}, err
	}
	return r.value, nil
}
func (t *Tape) Values(ctx context.Context, x Tensor) ([]float64, error) {
	v, err := t.Value(ctx, x)
	if err != nil {
		return nil, err
	}
	return resident.Download(ctx, t.w, v)
}

// Gradient returns a resident, read-only view after a successful Backward
// or VJP. Unreachable or constant nodes return ErrNoGradient. It is valid
// until another backward pass or Close; callers must not mutate it.
func (t *Tape) Gradient(x Tensor) (view.Vector[float64], error) {
	if t == nil || t.closed || t.w == nil {
		return view.Vector[float64]{}, autodiff.ErrClosed
	}
	r, err := t.get(x)
	if err != nil {
		return view.Vector[float64]{}, err
	}
	if !t.ready || !r.gradValid {
		return view.Vector[float64]{}, autodiff.ErrNoGradient
	}
	return r.grad, nil
}
func (t *Tape) Gradients(ctx context.Context, x Tensor) ([]float64, error) {
	if err := t.check(ctx); err != nil {
		return nil, err
	}
	v, err := t.Gradient(x)
	if err != nil {
		return nil, err
	}
	return resident.Download(ctx, t.w, v)
}
