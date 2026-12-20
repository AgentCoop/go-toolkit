// Package resident manages internal typed host/device workspace storage.
// Consumers must drain streams before closing their workspace. It does not
// change devices, synchronize unrelated work or silently transfer operands.
package resident

import (
	"context"
	"errors"
	"math"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/view"
)

var (
	ErrDimension = errors.New("resident: invalid dimensions")
	ErrContext   = errors.New("resident: nil context")
	ErrClosed    = errors.New("resident: closed workspace")
)

func contextError(ctx context.Context) error {
	if ctx == nil {
		return ErrContext
	}
	return ctx.Err()
}

// Workspace owns native allocations and tracks its open execution.
type Workspace struct {
	Exec    *compute.Execution
	buffers []*compute.Buffer
	closed  bool
}

func New(ctx context.Context, e *compute.Execution) (*Workspace, error) {
	if err := contextError(ctx); err != nil {
		return nil, err
	}
	if e == nil || e.Device() == nil {
		return nil, compute.ErrInvalidExecution
	}
	if err := e.Device().Validate(); err != nil {
		return nil, err
	}
	return &Workspace{Exec: e}, nil
}
func (w *Workspace) Close() error {
	if w == nil || w.closed {
		return nil
	}
	w.closed = true
	var err error
	for i := len(w.buffers) - 1; i >= 0; i-- {
		err = errors.Join(err, w.buffers[i].Close())
	}
	w.buffers = nil
	return err
}

func Alloc[T view.Scalar](ctx context.Context, w *Workspace, n int) (view.Vector[T], error) {
	var z view.Vector[T]
	if err := contextError(ctx); err != nil {
		return z, err
	}
	if w == nil || w.closed {
		return z, ErrClosed
	}
	size := view.DTypeOf[T]().Size()
	if n < 1 || n > math.MaxInt/size {
		return z, ErrDimension
	}
	if w.Exec.Device().ID().Kind == device.KindCPU {
		return view.NewVector(w.Exec.Device(), make([]T, n))
	}
	b, err := w.Exec.Allocate(ctx, n*size)
	if err != nil {
		return z, err
	}
	w.buffers = append(w.buffers, b)
	return view.NewBufferVector[T](b, n)
}

func Write[T view.Scalar](ctx context.Context, w *Workspace, v view.Vector[T], src []T) error {
	if err := contextError(ctx); err != nil {
		return err
	}
	if w == nil || w.closed {
		return ErrClosed
	}
	if err := v.ValidateFor(w.Exec); err != nil {
		return err
	}
	if len(src) != v.Len() || !v.IsContiguous() {
		return ErrDimension
	}
	if v.Buffer() != nil {
		return transfer.Upload(ctx, v, src)
	}
	d, off := v.HostStorage()
	copy(d[off:off+len(src)], src)
	return nil
}
func Read[T view.Scalar](ctx context.Context, w *Workspace, v view.Vector[T], dst []T) error {
	if err := contextError(ctx); err != nil {
		return err
	}
	if w == nil || w.closed {
		return ErrClosed
	}
	if err := v.ValidateFor(w.Exec); err != nil {
		return err
	}
	if len(dst) != v.Len() || !v.IsContiguous() {
		return ErrDimension
	}
	if v.Buffer() != nil {
		return transfer.Download(ctx, dst, v)
	}
	d, off := v.HostStorage()
	copy(dst, d[off:off+len(dst)])
	return nil
}
func Upload[T view.Scalar](ctx context.Context, w *Workspace, data []T) (view.Vector[T], error) {
	v, err := Alloc[T](ctx, w, len(data))
	if err != nil {
		return v, err
	}
	return v, Write(ctx, w, v, data)
}
func Download[T view.Scalar](ctx context.Context, w *Workspace, v view.Vector[T]) ([]T, error) {
	d := make([]T, v.Len())
	if err := Read(ctx, w, v, d); err != nil {
		return nil, err
	}
	return d, nil
}

func Matrix[T view.Scalar](v view.Vector[T], rows, cols int) (view.Matrix[T], error) {
	d, err := v.Dense().Reshape(descriptor.Shape{rows, cols})
	if err != nil {
		return view.Matrix[T]{}, err
	}
	return d.AsMatrix()
}
func AllocMatrix[T view.Scalar](ctx context.Context, w *Workspace, rows, cols int) (view.Matrix[T], view.Vector[T], error) {
	if rows < 1 || cols < 1 || rows > math.MaxInt/cols {
		return view.Matrix[T]{}, view.Vector[T]{}, ErrDimension
	}
	v, err := Alloc[T](ctx, w, rows*cols)
	if err != nil {
		return view.Matrix[T]{}, v, err
	}
	m, err := Matrix(v, rows, cols)
	return m, v, err
}
func UploadMatrix[T view.Scalar](ctx context.Context, w *Workspace, rows, cols int, data []T) (view.Matrix[T], error) {
	if rows < 1 || cols < 1 || rows > math.MaxInt/cols || rows*cols != len(data) {
		return view.Matrix[T]{}, ErrDimension
	}
	v, err := Upload(ctx, w, data)
	if err != nil {
		return view.Matrix[T]{}, err
	}
	return Matrix(v, rows, cols)
}
