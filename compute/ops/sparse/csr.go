package sparse

import (
	"context"
	"errors"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// CSRMatrix is a validated canonical CSR matrix. Host and device storage
// provide the same logical interface, without exposing implicit transfers.
type CSRMatrix[T vector.Number] interface {
	Device() *compute.Device
	ValidateFor(*compute.Execution) error
	Descriptor() descriptor.Descriptor
	Rows() int
	Cols() int
	ValuesView() view.Vector[T]
	// Regions returns values, offsets and indices in that order. Structural arrays are read-only.
	Regions() []view.Region
	HostRow(row int) (start, end int)
	HostColumn(entry int) int
	DeviceStructure() (view.Vector[int32], view.Vector[int32], bool)
	csrMatrix()
}

type HostCSR[T vector.Number, I view.Index] struct {
	a      view.CSR[T, I]
	values view.Vector[T]
}

func Host[T vector.Number, I view.Index](a view.CSR[T, I]) (HostCSR[T, I], error) {
	if err := a.ValidateStructure(); err != nil {
		return HostCSR[T, I]{}, err
	}
	v, err := view.NewVector(a.Device(), a.Values())
	if err != nil {
		return HostCSR[T, I]{}, err
	}
	return HostCSR[T, I]{a, v}, nil
}
func (HostCSR[T, I]) csrMatrix()                   {}
func (a HostCSR[T, I]) ValuesView() view.Vector[T] { return a.values }
func (a HostCSR[T, I]) Regions() []view.Region     { return a.a.Regions() }
func (a HostCSR[T, I]) HostRow(row int) (int, int) {
	return int(a.a.Offsets()[row]), int(a.a.Offsets()[row+1])
}
func (a HostCSR[T, I]) HostColumn(entry int) int { return int(a.a.Indices()[entry]) }
func (a HostCSR[T, I]) DeviceStructure() (view.Vector[int32], view.Vector[int32], bool) {
	return view.Vector[int32]{}, view.Vector[int32]{}, false
}

// DeviceCSR owns device buffers. Structural indices are int32, immutable
// after construction, and validated before the initial upload.
type DeviceCSR[T vector.Number] struct {
	dev              *compute.Device
	desc             descriptor.Descriptor
	offsets, indices view.Vector[int32]
	values           view.Vector[T]
	buffers          [3]*compute.Buffer
}

func (*DeviceCSR[T]) csrMatrix()                          {}
func (a *DeviceCSR[T]) Device() *compute.Device           { return a.dev }
func (a *DeviceCSR[T]) Rows() int                         { return a.desc.Shape[0] }
func (a *DeviceCSR[T]) Cols() int                         { return a.desc.Shape[1] }
func (a *DeviceCSR[T]) Descriptor() descriptor.Descriptor { return a.desc.Clone() }
func (a *DeviceCSR[T]) ValuesView() view.Vector[T]        { return a.values }
func (a *DeviceCSR[T]) Regions() []view.Region {
	if a == nil {
		return nil
	}
	return []view.Region{a.values.Region(), a.offsets.Region(), a.indices.Region()}
}
func (a *DeviceCSR[T]) HostRow(int) (int, int) { panic(view.ErrHostAccess) }
func (a *DeviceCSR[T]) HostColumn(int) int     { panic(view.ErrHostAccess) }

// DeviceStructure borrows read-only structural arrays for trusted kernels.
func (a *DeviceCSR[T]) DeviceStructure() (view.Vector[int32], view.Vector[int32], bool) {
	return a.offsets, a.indices, true
}
func (a *DeviceCSR[T]) ValidateFor(e *compute.Execution) error {
	if a == nil || a.dev == nil {
		return view.ErrInvalidView
	}
	if err := a.values.ValidateFor(e); err != nil {
		return err
	}
	if err := a.offsets.ValidateFor(e); err != nil {
		return err
	}
	return a.indices.ValidateFor(e)
}
func (a *DeviceCSR[T]) Close() error {
	if a == nil {
		return nil
	}
	var errs []error
	for _, b := range a.buffers {
		if b != nil {
			errs = append(errs, b.Close())
		}
	}
	return errors.Join(errs...)
}

// NewDeviceCSR validates and uploads canonical host structure and values.
func NewDeviceCSR[T vector.Number](ctx context.Context, e *compute.Execution, rows, cols int, offsets, indices []int32, values []T) (_ *DeviceCSR[T], resultErr error) {
	if e == nil || e.Device() == nil {
		return nil, compute.ErrInvalidExecution
	}
	if e.Device().ID().Kind == device.KindCPU {
		return nil, view.ErrUnsupportedStorage
	}
	d, err := descriptor.NewSparse(view.DTypeOf[T](), descriptor.CSR, descriptor.Shape{rows, cols})
	if err != nil {
		return nil, err
	}
	const maxI32 = 1<<31 - 1
	if rows >= maxI32 || cols > maxI32 || len(values) > maxI32 || len(offsets) != rows+1 || len(indices) != len(values) || offsets[0] != 0 || int(offsets[rows]) != len(values) {
		return nil, view.ErrInvalidStructure
	}
	for row := 0; row < rows; row++ {
		start, end := int(offsets[row]), int(offsets[row+1])
		if start < 0 || end < start || end > len(values) {
			return nil, view.ErrInvalidStructure
		}
		prev := -1
		for i := start; i < end; i++ {
			col := int(indices[i])
			if col <= prev || col >= cols {
				return nil, fmt.Errorf("%w: CSR column", view.ErrInvalidStructure)
			}
			prev = col
		}
	}
	a := &DeviceCSR[T]{dev: e.Device(), desc: d}
	ok := false
	defer func() {
		if !ok {
			resultErr = errors.Join(resultErr, a.Close())
		}
	}()
	a.buffers[0], a.offsets, err = upload(ctx, e, offsets)
	if err != nil {
		return nil, err
	}
	a.buffers[1], a.indices, err = upload(ctx, e, indices)
	if err != nil {
		return nil, err
	}
	a.buffers[2], a.values, err = upload(ctx, e, values)
	if err != nil {
		return nil, err
	}
	ok = true
	return a, nil
}
func upload[T view.Scalar](ctx context.Context, e *compute.Execution, data []T) (*compute.Buffer, view.Vector[T], error) {
	var v view.Vector[T]
	size := view.DTypeOf[T]().Size()
	if len(data) > int(^uint(0)>>1)/size {
		return nil, v, view.ErrBounds
	}
	b, err := e.Allocate(ctx, len(data)*size)
	if err != nil {
		return nil, v, err
	}
	v, err = view.NewBufferVector[T](b, len(data))
	if err == nil {
		err = transfer.Upload(ctx, v, data)
	}
	return b, v, err
}

func (a HostCSR[T, I]) Device() *compute.Device                { return a.a.Device() }
func (a HostCSR[T, I]) ValidateFor(e *compute.Execution) error { return a.a.ValidateFor(e) }
func (a HostCSR[T, I]) Descriptor() descriptor.Descriptor      { return a.a.Descriptor() }
func (a HostCSR[T, I]) Rows() int                              { return a.a.Rows() }
func (a HostCSR[T, I]) Cols() int                              { return a.a.Cols() }
