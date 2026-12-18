package descriptor

import (
	"errors"
	"fmt"
	"slices"
)

var (
	// ErrInvalidStrides reports rank/stride mismatch or strides on sparse metadata.
	ErrInvalidStrides = errors.New("compute/descriptor: invalid strides")

	// ErrNotStrided reports a request for dense storage bounds of sparse data.
	ErrNotStrided = errors.New("compute/descriptor: not a strided layout")
)

// Descriptor describes logical data without owning storage, device placement,
// sparse indices or a base offset. Strides are signed element offsets; zero
// strides allow broadcasting and negative strides allow reversed views.
// Descriptors are mutable values; use Clone when passing ownership and treat
// them as read-only during shared operations.
type Descriptor struct {
	DType   DType
	Layout  Layout
	Shape   Shape
	Strides []int
}

// NewStrided validates and copies shape and strides.
func NewStrided(dtype DType, shape Shape, strides []int) (Descriptor, error) {
	d := Descriptor{DType: dtype, Layout: Strided, Shape: shape.Clone(), Strides: slices.Clone(strides)}
	if err := d.Validate(); err != nil {
		return Descriptor{}, err
	}
	return d, nil
}

// NewContiguous constructs a C-order dense descriptor.
func NewContiguous(dtype DType, shape Shape) (Descriptor, error) {
	strides, err := shape.ContiguousStrides()
	if err != nil {
		return Descriptor{}, err
	}
	return NewStrided(dtype, shape, strides)
}

// NewSparse constructs logical sparse metadata (not a sparse storage object).
func NewSparse(dtype DType, layout Layout, shape Shape) (Descriptor, error) {
	if !layout.IsSparse() {
		return Descriptor{}, fmt.Errorf("%w: %s is not sparse", ErrInvalidLayout, layout)
	}
	d := Descriptor{DType: dtype, Layout: layout, Shape: shape.Clone()}
	if err := d.Validate(); err != nil {
		return Descriptor{}, err
	}
	return d, nil
}

// Clone detaches dimension and stride slices.
func (d Descriptor) Clone() Descriptor {
	d.Shape = d.Shape.Clone()
	d.Strides = slices.Clone(d.Strides)
	return d
}

// Validate checks scalar/layout metadata, dimensions, stride count and dense
// relative element bounds. It does not check whether actual storage covers
// those bounds, sparse index structure, mutability, aliasing, or placement.
// Sparse shapes may have a logical element count larger than maxInt.
func (d Descriptor) Validate() error {
	if !d.DType.Valid() {
		return fmt.Errorf("%w: %s", ErrInvalidDType, d.DType)
	}
	if !d.Layout.Valid() {
		return fmt.Errorf("%w: %s", ErrInvalidLayout, d.Layout)
	}
	if err := d.Shape.Validate(); err != nil {
		return err
	}
	if d.Layout.IsSparse() {
		if len(d.Strides) != 0 {
			return ErrInvalidStrides
		}
		if d.Layout == COO && len(d.Shape) == 0 || d.Layout != COO && len(d.Shape) != 2 {
			return fmt.Errorf("%w: %s rank %d", ErrInvalidShape, d.Layout, len(d.Shape))
		}
		return nil
	}
	if len(d.Shape) != len(d.Strides) {
		return fmt.Errorf("%w: rank %d, strides %d", ErrInvalidStrides, len(d.Shape), len(d.Strides))
	}
	_, err := d.denseBounds()
	return err
}

// NumElements returns the logical element count, not the physical storage
// length or the number of sparse nonzeros.
func (d Descriptor) NumElements() (int, error) {
	if err := d.Validate(); err != nil {
		return 0, err
	}
	return d.Shape.NumElements()
}

// Bounds are the inclusive relative element offsets of a strided descriptor.
// If Empty is true, Min and Max are zero and no storage is accessed.
type Bounds struct {
	Min, Max int
	Empty    bool
}

// ElementBounds returns the relative min/max element offsets. The actual
// view must add its base offset and validate the resulting storage interval.
func (d Descriptor) ElementBounds() (Bounds, error) {
	if err := d.Validate(); err != nil {
		return Bounds{}, err
	}
	if d.Layout != Strided {
		return Bounds{}, ErrNotStrided
	}
	return d.denseBounds()
}

// StorageSpan returns the number of elements in the interval covering the view
// (including potential gaps), not the number of distinct elements accessed.
func (d Descriptor) StorageSpan() (int, error) {
	b, err := d.ElementBounds()
	if err != nil {
		return 0, err
	}
	return b.span()
}

// ByteSpan returns the storage span in bytes with overflow checking.
func (d Descriptor) ByteSpan() (int, error) {
	n, err := d.StorageSpan()
	if err != nil {
		return 0, err
	}
	if n > maxInt/d.DType.Size() {
		return 0, ErrOverflow
	}
	return n * d.DType.Size(), nil
}

// IsContiguous reports valid C-order contiguous dense metadata. Singleton axes
// may have arbitrary strides; scalars and empty dense operands are contiguous.
func (d Descriptor) IsContiguous() bool { return d.isContiguous(false) }

// IsColumnMajor reports valid Fortran-order contiguous dense metadata, with
// the first dimension varying fastest.
func (d Descriptor) IsColumnMajor() bool { return d.isContiguous(true) }

func (d Descriptor) isContiguous(columnMajor bool) bool {
	if d.Layout != Strided || d.Validate() != nil {
		return false
	}
	for _, n := range d.Shape {
		if n == 0 {
			return true
		}
	}
	step := 1
	for axis := 0; axis < len(d.Shape); axis++ {
		i := axis
		if !columnMajor {
			i = len(d.Shape) - 1 - axis
		}
		if d.Shape[i] > 1 && d.Strides[i] != step {
			return false
		}
		// Validate has already checked the logical element count.
		step *= d.Shape[i]
	}
	return true
}

func (d Descriptor) denseBounds() (Bounds, error) {
	count, err := d.Shape.NumElements()
	if err != nil {
		return Bounds{}, err
	}
	if count == 0 {
		return Bounds{Empty: true}, nil
	}
	var b Bounds
	for i, n := range d.Shape {
		delta, err := checkedExtent(n-1, d.Strides[i])
		if err != nil {
			return Bounds{}, err
		}
		if delta < 0 {
			if b.Min < minInt-delta {
				return Bounds{}, ErrOverflow
			}
			b.Min += delta
		} else {
			if b.Max > maxInt-delta {
				return Bounds{}, ErrOverflow
			}
			b.Max += delta
		}
	}
	if _, err := b.span(); err != nil {
		return Bounds{}, err
	}
	return b, nil
}

func (b Bounds) span() (int, error) {
	if b.Empty {
		return 0, nil
	}
	// Min <= 0 <= Max. Check the subtraction and the inclusive endpoint.
	if b.Max > maxInt+b.Min || b.Max-b.Min == maxInt {
		return 0, ErrOverflow
	}
	return b.Max - b.Min + 1, nil
}
