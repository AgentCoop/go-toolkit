// Package resident adapts the shared algorithm workspace to learning errors.
package resident

import (
	"context"
	"errors"
	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/learning"
	"go-toolkit/compute"
	"go-toolkit/compute/view"
)

type Workspace = resident.Workspace

func adapt(err error) error {
	if errors.Is(err, resident.ErrDimension) {
		return learning.ErrDimension
	}
	if errors.Is(err, resident.ErrContext) {
		return learning.ErrInvalidContext
	}
	return err
}
func New(ctx context.Context, e *compute.Execution) (*Workspace, error) {
	w, err := resident.New(ctx, e)
	return w, adapt(err)
}
func Alloc[T view.Scalar](ctx context.Context, w *Workspace, n int) (view.Vector[T], error) {
	v, err := resident.Alloc[T](ctx, w, n)
	return v, adapt(err)
}
func Write[T view.Scalar](ctx context.Context, w *Workspace, v view.Vector[T], src []T) error {
	return adapt(resident.Write(ctx, w, v, src))
}
func Read[T view.Scalar](ctx context.Context, w *Workspace, v view.Vector[T], dst []T) error {
	return adapt(resident.Read(ctx, w, v, dst))
}
func Upload[T view.Scalar](ctx context.Context, w *Workspace, src []T) (view.Vector[T], error) {
	v, err := resident.Upload(ctx, w, src)
	return v, adapt(err)
}
func Download[T view.Scalar](ctx context.Context, w *Workspace, v view.Vector[T]) ([]T, error) {
	data, err := resident.Download(ctx, w, v)
	return data, adapt(err)
}
func Matrix[T view.Scalar](v view.Vector[T], rows, cols int) (view.Matrix[T], error) {
	return resident.Matrix(v, rows, cols)
}
func AllocMatrix[T view.Scalar](ctx context.Context, w *Workspace, rows, cols int) (view.Matrix[T], view.Vector[T], error) {
	m, v, err := resident.AllocMatrix[T](ctx, w, rows, cols)
	return m, v, adapt(err)
}
func UploadMatrix[T view.Scalar](ctx context.Context, w *Workspace, rows, cols int, data []T) (view.Matrix[T], error) {
	m, err := resident.UploadMatrix(ctx, w, rows, cols, data)
	return m, adapt(err)
}
