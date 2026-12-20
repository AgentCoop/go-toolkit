// Package resident owns scratch memory for compute-backed model fitting.
// Public fit functions accept host data and explicitly upload it once as
// needed; the returned model does not own device storage.
package resident

import (
	"context"
	"errors"
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/view"
)

type Workspace struct {
	Exec    *compute.Execution
	buffers []*compute.Buffer
}

func New(ctx context.Context, e *compute.Execution) (*Workspace, error) {
	if err := check.Context(ctx); err != nil {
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
	var err error
	for i := len(w.buffers) - 1; i >= 0; i-- {
		err = errors.Join(err, w.buffers[i].Close())
	}
	w.buffers = nil
	return err
}

func Alloc[T view.Scalar](ctx context.Context, w *Workspace, n int) (view.Vector[T], error) {
	var z view.Vector[T]
	if err := check.Context(ctx); err != nil {
		return z, err
	}
	size := view.DTypeOf[T]().Size()
	if n < 1 || n > math.MaxInt/size {
		return z, learning.ErrDimension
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
	if err := check.Context(ctx); err != nil {
		return err
	}
	if err := v.ValidateFor(w.Exec); err != nil {
		return err
	}
	if len(src) != v.Len() || !v.IsContiguous() {
		return learning.ErrDimension
	}
	if v.Buffer() != nil {
		return transfer.Upload(ctx, v, src)
	}
	d, off := v.HostStorage()
	copy(d[off:off+len(src)], src)
	return nil
}
func Read[T view.Scalar](ctx context.Context, w *Workspace, v view.Vector[T], dst []T) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if err := v.ValidateFor(w.Exec); err != nil {
		return err
	}
	if len(dst) != v.Len() || !v.IsContiguous() {
		return learning.ErrDimension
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
		return view.Matrix[T]{}, view.Vector[T]{}, learning.ErrDimension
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
		return view.Matrix[T]{}, learning.ErrDimension
	}
	v, err := Upload(ctx, w, data)
	if err != nil {
		return view.Matrix[T]{}, err
	}
	return Matrix(v, rows, cols)
}
