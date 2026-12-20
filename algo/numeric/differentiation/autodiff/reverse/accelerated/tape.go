// Package accelerated records dense float32 and float64 computations and differentiates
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
	"go-toolkit/compute/ops/tensor"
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
	reshape
	sliceFlat
	remap
	concatCols
	rowReduce
	broadcastRow
	batchMatMul
)

type record[T Real] struct {
	value, grad       view.Vector[T]
	rows, cols        int
	active, gradValid bool
	op                operation
	u                 rule.Unary
	b                 rule.Binary
	p                 float64
	start             int
	rowKind           tensor.RowKind
	batch             batchShape
	offsets, indices  view.Vector[int32]
}

// Tape owns a private ordered stream, intermediate values and gradients.
// It is not concurrency-safe. Forward methods enqueue work; Backward/VJP
// synchronize once and publish gradients only after successful validation.
// Call Close to drain work and release storage, even after errors.
type TapeOf[T Real] struct {
	vo               vector.Operations[T]
	eo               elementwise.Operations[T]
	lo               linalg.Operations[T]
	ro               reduction.Operations[T]
	to               tensor.Operations[T]
	w                *resident.Workspace
	meta             *resident.Workspace
	planW            *resident.Workspace
	plans            map[remapKey]remapPlan
	planBytes        int
	pending          []blendUpdate[T]
	pool             map[int][]view.Vector[T]
	used             map[int]int
	stream           *compute.Stream
	graph            dag.Tape[*record[T]]
	temps            map[[2]int]view.Vector[T]
	ones             map[int]view.Vector[T]
	gradients        []*record[T]
	flags            view.Vector[int64]
	ready, closed    bool
	rng              uint64
	broken, closeErr error
}

// Real is the supported numerical precision.
type Real interface{ float32 | float64 }

// Tape preserves the original float64 API.
type Tape = TapeOf[float64]

// Tape32 is the float32 specialization of the same reverse-mode engine.
type Tape32 = TapeOf[float32]

func New(ctx context.Context, e *compute.Execution) (*Tape, error) {
	return newTape(ctx, e, vector.Float64(), elementwise.Float64(), linalg.Float64(), reduction.Float64(), tensor.Float64())
}
func NewFloat32(ctx context.Context, e *compute.Execution) (*Tape32, error) {
	return newTape(ctx, e, vector.Float32(), elementwise.Float32(), linalg.Float32(), reduction.Float32(), tensor.Float32())
}
func newTape[T Real](ctx context.Context, e *compute.Execution, vo vector.Operations[T], eo elementwise.Operations[T], lo linalg.Operations[T], ro reduction.Operations[T], to tensor.Operations[T]) (*TapeOf[T], error) {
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
	meta, err := resident.New(ctx, e)
	if err != nil {
		return nil, errors.Join(err, s.Close(), w.Close())
	}
	planW, err := resident.New(ctx, e)
	if err != nil {
		return nil, errors.Join(err, meta.Close(), s.Close(), w.Close())
	}
	return &TapeOf[T]{planW: planW, plans: make(map[remapKey]remapPlan), vo: vo, eo: eo, lo: lo, ro: ro, to: to, w: w, meta: meta, pool: make(map[int][]view.Vector[T]), used: make(map[int]int), stream: s, temps: make(map[[2]int]view.Vector[T]), ones: make(map[int]view.Vector[T])}, nil
}

func (t *TapeOf[T]) Close() error {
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
	if t.meta != nil {
		t.closeErr = errors.Join(t.closeErr, t.meta.Close())
	}
	if t.planW != nil {
		t.closeErr = errors.Join(t.closeErr, t.planW.Close())
	}
	t.plans = nil
	t.pending = nil
	t.pool = nil
	t.used = nil
	t.graph.Reset()
	t.temps = nil
	t.ones = nil
	t.gradients = nil
	t.flags = view.Vector[int64]{}
	return t.closeErr
}

func (t *TapeOf[T]) check(ctx context.Context) error {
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
func (t *TapeOf[T]) fail(err error) error {
	if err != nil {
		t.broken = err
		t.ready = false
	}
	return err
}
func finiteCast[T Real](p float64) bool {
	v := float64(T(p))
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
func shape(rows, cols int) bool {
	return rows > 0 && cols > 0 && rows <= math.MaxInt/cols && rows*cols <= math.MaxInt/8
}

// Execution returns the caller-selected execution while the tape is open.
func (t *TapeOf[T]) Execution() *compute.Execution {
	if t == nil || t.closed || t.w == nil {
		return nil
	}
	return t.w.Exec
}

// Validate checks an existing tensor without synchronizing the stream.
func (t *TapeOf[T]) Validate(ctx context.Context, x Tensor) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	_, err := t.get(x)
	return err
}
func (t *TapeOf[T]) get(v Tensor) (*record[T], error) { return t.graph.Value(v.id) }
func (t *TapeOf[T]) makeRecord(ctx context.Context, r *record[T], parents ...Tensor) (Tensor, error) {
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
func (t *TapeOf[T]) allocate(ctx context.Context, rows, cols int, active bool, op operation) (*record[T], error) {
	if !shape(rows, cols) {
		return nil, autodiff.ErrDimension
	}
	v, err := t.allocateValue(ctx, rows*cols)
	if err != nil {
		return nil, t.fail(err)
	}
	return &record[T]{value: v, rows: rows, cols: cols, active: active, op: op}, nil
}
func (t *TapeOf[T]) temp(ctx context.Context, n, slot int) (view.Vector[T], error) {
	key := [2]int{n, slot}
	if v, ok := t.temps[key]; ok {
		return v, nil
	}
	v, err := resident.Alloc[T](ctx, t.w, n)
	if err == nil {
		t.temps[key] = v
	}
	return v, err
}
func (t *TapeOf[T]) oneVector(ctx context.Context, n int) (view.Vector[T], error) {
	if v, ok := t.ones[n]; ok {
		return v, nil
	}
	v, err := resident.Alloc[T](ctx, t.w, n)
	if err != nil {
		return v, err
	}
	if err = t.vo.FillAsync(ctx, t.stream, v, 1); err != nil {
		return v, err
	}
	t.ones[n] = v
	return v, nil
}
func matrix[T Real](v view.Vector[T], r, c int) view.Matrix[T] {
	// Shapes and contiguity are checked before recording. If borrowed
	// storage has expired, return an invalid view for typed-op validation
	// instead of panicking on a lifecycle error.
	m, _ := resident.Matrix(v, r, c)
	return m
}

// Input explicitly copies a host row-major slice to tape-owned storage.
// Input with requiresGrad=false is a constant.
func (t *TapeOf[T]) Input(ctx context.Context, rows, cols int, data []T, requiresGrad bool) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	if !shape(rows, cols) || len(data) != rows*cols {
		return Tensor{}, autodiff.ErrDimension
	}
	for _, v := range data {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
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
func (t *TapeOf[T]) Borrow(ctx context.Context, rows, cols int, v view.Vector[T], requiresGrad bool) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	if err := v.ValidateFor(t.w.Exec); err != nil {
		return Tensor{}, err
	}
	if !shape(rows, cols) || v.Len() != rows*cols || !v.IsContiguous() {
		return Tensor{}, autodiff.ErrDimension
	}
	return t.makeRecord(ctx, &record[T]{value: v, rows: rows, cols: cols, active: requiresGrad, op: leaf})
}

// Wait drains the forward stream. On a submission/deferred error the tape
// is unusable; Close still drains work and releases allocations.
func (t *TapeOf[T]) Wait(ctx context.Context) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	return t.fail(t.stream.Synchronize(ctx))
}

// Value returns a borrowed read-only value view after synchronization.
// It remains valid until Reset or Close (or the owner of borrowed input frees it).
func (t *TapeOf[T]) Value(ctx context.Context, x Tensor) (view.Vector[T], error) {
	if err := t.check(ctx); err != nil {
		return view.Vector[T]{}, err
	}
	r, err := t.get(x)
	if err != nil {
		return view.Vector[T]{}, err
	}
	if err = t.Wait(ctx); err != nil {
		return view.Vector[T]{}, err
	}
	return r.value, nil
}
func (t *TapeOf[T]) Values(ctx context.Context, x Tensor) ([]T, error) {
	v, err := t.Value(ctx, x)
	if err != nil {
		return nil, err
	}
	return resident.Download(ctx, t.w, v)
}

// Gradient returns a resident, read-only view after a successful Backward
// or VJP. Unreachable or constant nodes return ErrNoGradient. It is valid
// until another backward pass, Reset or Close; callers must not mutate it.
func (t *TapeOf[T]) Gradient(x Tensor) (view.Vector[T], error) {
	if t == nil || t.closed || t.w == nil {
		return view.Vector[T]{}, autodiff.ErrClosed
	}
	r, err := t.get(x)
	if err != nil {
		return view.Vector[T]{}, err
	}
	if !t.ready || !r.gradValid {
		return view.Vector[T]{}, autodiff.ErrNoGradient
	}
	return r.grad, nil
}
func (t *TapeOf[T]) Gradients(ctx context.Context, x Tensor) ([]T, error) {
	if err := t.check(ctx); err != nil {
		return nil, err
	}
	v, err := t.Gradient(x)
	if err != nil {
		return nil, err
	}
	return resident.Download(ctx, t.w, v)
}
