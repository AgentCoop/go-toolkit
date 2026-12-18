package view

import (
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
)

// sparseView borrows numerical values and immutable logical shape metadata.
type sparseView[T Scalar] struct {
	dev    *compute.Device
	desc   descriptor.Descriptor
	values []T
}

// Valid reports structural initialization, not runtime liveness.
func (v sparseView[T]) Valid() bool { return v.dev != nil }

// Device returns the exact runtime-owned CPU handle.
func (v sparseView[T]) Device() *compute.Device { return v.dev }

// Descriptor returns detached sparse logical metadata.
func (v sparseView[T]) Descriptor() descriptor.Descriptor { return v.desc.Clone() }

// Rows returns the logical row count.
func (v sparseView[T]) Rows() int {
	if !v.Valid() {
		return 0
	}
	return v.desc.Shape[0]
}

// Cols returns the logical column count.
func (v sparseView[T]) Cols() int {
	if !v.Valid() {
		return 0
	}
	return v.desc.Shape[1]
}

// NNZ returns the number of stored entries, including explicitly stored zeros.
// COO may count several stored entries at the same coordinate.
func (v sparseView[T]) NNZ() int { return len(v.values) }

// Values returns borrowed mutable numerical entries. Structural arrays must
// remain read-only for a view's lifetime.
func (v sparseView[T]) Values() []T { return v.values }

// ValidateFor checks exact opened device ownership and runtime liveness. It
// does not re-scan the sparse structure; construction validated that structure.
func (v sparseView[T]) ValidateFor(exec *compute.Execution) error { return validateFor(v.dev, exec) }

func newSparse[T Scalar](dev *compute.Device, rows, cols int, layout descriptor.Layout, values []T) (sparseView[T], error) {
	if err := validateHostDevice(dev); err != nil {
		return sparseView[T]{}, err
	}
	d, err := descriptor.NewSparse(DTypeOf[T](), layout, descriptor.Shape{rows, cols})
	if err != nil {
		return sparseView[T]{}, err
	}
	return sparseView[T]{dev: dev, desc: d, values: values[:len(values):len(values)]}, nil
}

// COO borrows 2-D coordinate entries. Unsorted coordinates and duplicate
// entries are allowed for assembly; conversion/reduction semantics belong in
// numerical/storage algorithms, not this view.
type COO[T Scalar, I Index] struct {
	sparseView[T]
	rows, cols []I
}

// NewCOO validates bounds and entry-array lengths without copying storage.
func NewCOO[T Scalar, I Index](dev *compute.Device, rows, cols int, rowIndices, colIndices []I, values []T) (COO[T, I], error) {
	s, err := newSparse(dev, rows, cols, descriptor.COO, values)
	if err != nil {
		return COO[T, I]{}, err
	}
	v := COO[T, I]{sparseView: s, rows: rowIndices[:len(rowIndices):len(rowIndices)], cols: colIndices[:len(colIndices):len(colIndices)]}
	if err := v.ValidateStructure(); err != nil {
		return COO[T, I]{}, err
	}
	return v, nil
}

// RowIndices returns borrowed read-only coordinate indices.
func (v COO[T, I]) RowIndices() []I { return v.rows }

// ColIndices returns borrowed read-only coordinate indices.
func (v COO[T, I]) ColIndices() []I { return v.cols }

// ValidateStructure rechecks structural arrays without modifying them.
func (v COO[T, I]) ValidateStructure() error {
	if !v.Valid() {
		return ErrInvalidView
	}
	if len(v.rows) != v.NNZ() || len(v.cols) != v.NNZ() {
		return ErrInvalidStructure
	}
	if overlapSlices(v.rows, v.values) || overlapSlices(v.cols, v.values) {
		return fmt.Errorf("%w: indices overlap mutable values", ErrInvalidStructure)
	}
	for i, row := range v.rows {
		if _, ok := indexInt(row, v.Rows()); !ok {
			return fmt.Errorf("%w: row index at entry %d", ErrInvalidStructure, i)
		}
		if _, ok := indexInt(v.cols[i], v.Cols()); !ok {
			return fmt.Errorf("%w: column index at entry %d", ErrInvalidStructure, i)
		}
	}
	return nil
}

// compressedView is a canonical CSR/CSC structure: offsets are monotone and
// indices in each major segment are strictly increasing (no duplicates).
type compressedView[T Scalar, I Index] struct {
	sparseView[T]
	offsets, indices []I
}

// Offsets returns borrowed read-only compressed offsets.
func (v compressedView[T, I]) Offsets() []I { return v.offsets }

// Indices returns borrowed read-only minor-axis indices.
func (v compressedView[T, I]) Indices() []I { return v.indices }

// ValidateStructure rechecks canonical compressed storage. Borrowers must not
// mutate structural arrays while the view is in use.
func (v compressedView[T, I]) ValidateStructure() error {
	if !v.Valid() {
		return ErrInvalidView
	}
	major, minor := v.Rows(), v.Cols()
	if v.desc.Layout == descriptor.CSC {
		major, minor = minor, major
	}
	if major == int(^uint(0)>>1) || len(v.offsets) != major+1 || len(v.indices) != v.NNZ() {
		return fmt.Errorf("%w: offset/index lengths", ErrInvalidStructure)
	}
	if overlapSlices(v.offsets, v.values) || overlapSlices(v.indices, v.values) {
		return fmt.Errorf("%w: structural arrays overlap mutable values", ErrInvalidStructure)
	}
	if v.offsets[0] != 0 {
		return fmt.Errorf("%w: first offset must be zero", ErrInvalidStructure)
	}
	n := v.NNZ()
	prev := 0
	for j := 0; j < major; j++ {
		end, ok := nonnegativeInt(v.offsets[j+1])
		if !ok || end < prev || end > n {
			return fmt.Errorf("%w: offset %d", ErrInvalidStructure, j+1)
		}
		last := -1
		for k := prev; k < end; k++ {
			idx, ok := indexInt(v.indices[k], minor)
			if !ok || idx <= last {
				return fmt.Errorf("%w: noncanonical or out-of-range index at %d", ErrInvalidStructure, k)
			}
			last = idx
		}
		prev = end
	}
	if prev != n {
		return fmt.Errorf("%w: final offset must equal stored entries", ErrInvalidStructure)
	}
	return nil
}

// CSR is a borrowed canonical compressed sparse row view.
type CSR[T Scalar, I Index] struct{ compressedView[T, I] }

// CSC is a borrowed canonical compressed sparse column view.
type CSC[T Scalar, I Index] struct{ compressedView[T, I] }

// NewCSR validates compressed rows and strictly increasing column indices.
func NewCSR[T Scalar, I Index](dev *compute.Device, rows, cols int, offsets, indices []I, values []T) (CSR[T, I], error) {
	v, err := newCompressed(dev, rows, cols, descriptor.CSR, offsets, indices, values)
	return CSR[T, I]{v}, err
}

// NewCSC validates compressed columns and strictly increasing row indices.
func NewCSC[T Scalar, I Index](dev *compute.Device, rows, cols int, offsets, indices []I, values []T) (CSC[T, I], error) {
	v, err := newCompressed(dev, rows, cols, descriptor.CSC, offsets, indices, values)
	return CSC[T, I]{v}, err
}

func newCompressed[T Scalar, I Index](dev *compute.Device, rows, cols int, layout descriptor.Layout, offsets, indices []I, values []T) (compressedView[T, I], error) {
	s, err := newSparse(dev, rows, cols, layout, values)
	if err != nil {
		return compressedView[T, I]{}, err
	}
	v := compressedView[T, I]{sparseView: s, offsets: offsets[:len(offsets):len(offsets)], indices: indices[:len(indices):len(indices)]}
	if err := v.ValidateStructure(); err != nil {
		return compressedView[T, I]{}, err
	}
	return v, nil
}

// Round-trip conversion rejects negative values and overflow for both signed
// and unsigned index types, including on 32-bit Go targets.
func nonnegativeInt[I Index](v I) (int, bool) {
	n := int(v)
	return n, n >= 0 && I(n) == v
}

func indexInt[I Index](v I, limit int) (int, bool) {
	n, ok := nonnegativeInt(v)
	return n, ok && n < limit
}

// Transpose exchanges row and column coordinates without copying entries.
func (v COO[T, I]) Transpose() COO[T, I] {
	if !v.Valid() {
		return COO[T, I]{}
	}
	v.desc = v.desc.Clone()
	v.desc.Shape[0], v.desc.Shape[1] = v.desc.Shape[1], v.desc.Shape[0]
	v.rows, v.cols = v.cols, v.rows
	return v
}

// Transpose returns a CSC view of the same canonical compressed storage.
func (v CSR[T, I]) Transpose() CSC[T, I] {
	if !v.Valid() {
		return CSC[T, I]{}
	}
	h := v.compressedView
	h.desc = h.desc.Clone()
	h.desc.Shape[0], h.desc.Shape[1] = h.desc.Shape[1], h.desc.Shape[0]
	h.desc.Layout = descriptor.CSC
	return CSC[T, I]{h}
}

// Transpose returns a CSR view of the same canonical compressed storage.
func (v CSC[T, I]) Transpose() CSR[T, I] {
	if !v.Valid() {
		return CSR[T, I]{}
	}
	h := v.compressedView
	h.desc = h.desc.Clone()
	h.desc.Shape[0], h.desc.Shape[1] = h.desc.Shape[1], h.desc.Shape[0]
	h.desc.Layout = descriptor.CSR
	return CSR[T, I]{h}
}

// Row returns the borrowed column indices and mutable values of one CSR row.
// The returned indices must be treated as read-only.
func (v CSR[T, I]) Row(row int) ([]I, []T, error) {
	return v.segment(row, v.Rows())
}

// Col returns the borrowed row indices and mutable values of one CSC column.
// The returned indices must be treated as read-only.
func (v CSC[T, I]) Col(col int) ([]I, []T, error) {
	return v.segment(col, v.Cols())
}

func (v compressedView[T, I]) segment(index, major int) ([]I, []T, error) {
	if !v.Valid() {
		return nil, nil, ErrInvalidView
	}
	if index < 0 || index >= major {
		return nil, nil, ErrIndex
	}
	start, startOK := nonnegativeInt(v.offsets[index])
	end, endOK := nonnegativeInt(v.offsets[index+1])
	if !startOK || !endOK || start > end || end > v.NNZ() {
		return nil, nil, ErrInvalidStructure
	}
	return v.indices[start:end:end], v.values[start:end:end], nil
}
