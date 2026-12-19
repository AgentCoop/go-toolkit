package accelerated

import (
	"context"
	"errors"
	"math"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/view"
)

// arena owns per-solve device allocations. CPU vectors use ordinary Go
// storage because the CPU compute provider operates on borrowed slices.
type arena struct {
	exec    *compute.Execution
	buffers []*compute.Buffer
}

func allocVector[T view.Scalar](ctx context.Context, a *arena, n int) (view.Vector[T], error) {
	var zero view.Vector[T]
	size := view.DTypeOf[T]().Size()
	if n < 1 || n > math.MaxInt/size {
		return zero, ode.ErrInvalidProblem
	}
	if a.exec.Device().ID().Kind == device.KindCPU {
		return view.NewVector(a.exec.Device(), make([]T, n))
	}
	b, err := a.exec.Allocate(ctx, n*size)
	if err != nil {
		return zero, err
	}
	a.buffers = append(a.buffers, b)
	return view.NewBufferVector[T](b, n)
}
func (a *arena) closeExcept(keep *compute.Buffer) error {
	var err error
	for i := len(a.buffers) - 1; i >= 0; i-- {
		if b := a.buffers[i]; b != keep {
			err = errors.Join(err, b.Close())
		}
	}
	a.buffers = nil
	return err
}
func read[T view.Scalar](ctx context.Context, v view.Vector[T], out []T) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !v.Valid() {
		return ode.ErrInvalidProblem
	}
	if err := v.Device().Validate(); err != nil {
		return err
	}
	if v.Buffer() != nil {
		return transfer.Download(ctx, out, v)
	}
	if len(out) != v.Len() {
		return ode.ErrInvalidProblem
	}
	for i := range out {
		out[i] = v.At(i)
	}
	return nil
}
func write[T view.Scalar](ctx context.Context, v view.Vector[T], src []T) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !v.Valid() {
		return ode.ErrInvalidProblem
	}
	if err := v.Device().Validate(); err != nil {
		return err
	}
	if v.Buffer() != nil {
		return transfer.Upload(ctx, v, src)
	}
	if len(src) != v.Len() {
		return ode.ErrInvalidProblem
	}
	for i, x := range src {
		v.Set(i, x)
	}
	return nil
}
func strided[T view.Scalar](v view.Vector[T], length, stride int) (view.Vector[T], error) {
	if b := v.Buffer(); b != nil {
		d, err := descriptor.NewStrided(view.DTypeOf[T](), descriptor.Shape{length}, []int{stride})
		if err != nil {
			return view.Vector[T]{}, err
		}
		x, err := view.FromBuffer[T](b, v.Offset(), d)
		if err != nil {
			return view.Vector[T]{}, err
		}
		return x.AsVector()
	}
	data, off := v.HostStorage()
	return view.NewStridedVector(v.Device(), data, off, length, stride)
}
func matrix(v view.Vector[float64], n, m int) (view.Matrix[float64], error) {
	d, err := v.Dense().Reshape(descriptor.Shape{n, m})
	if err != nil {
		return view.Matrix[float64]{}, err
	}
	return d.AsMatrix()
}
