package sparse

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"sort"
)

// COOToCSR assembles canonical CSR storage on the same host device.
// Duplicate coordinates are summed in stable input order; explicit zeros
// are retained. The result owns new Go slices, never mutates the input.
func COOToCSR[T vector.Number, I view.Index](ctx context.Context, a view.COO[T, I]) (view.CSR[T, int], error) {
	var zero view.CSR[T, int]
	if ctx == nil {
		return zero, compute.ErrInvalidContext
	}
	if err := ctx.Err(); err != nil {
		return zero, err
	}
	if err := a.ValidateStructure(); err != nil {
		return zero, err
	}
	if a.Rows() == int(^uint(0)>>1) {
		return zero, view.ErrBounds
	}
	type entry struct {
		row, col int
		value    T
	}
	entries := make([]entry, a.NNZ())
	for i, v := range a.Values() {
		if i%4096 == 0 {
			if err := ctx.Err(); err != nil {
				return zero, err
			}
		}
		entries[i] = entry{int(a.RowIndices()[i]), int(a.ColIndices()[i]), v}
	}
	sort.SliceStable(entries, func(i, j int) bool {
		return entries[i].row < entries[j].row || entries[i].row == entries[j].row && entries[i].col < entries[j].col
	})
	offsets := make([]int, a.Rows()+1)
	indices := make([]int, 0, len(entries))
	values := make([]T, 0, len(entries))
	for i, v := range entries {
		if i%4096 == 0 {
			if err := ctx.Err(); err != nil {
				return zero, err
			}
		}
		if i > 0 && entries[i-1].row == v.row && entries[i-1].col == v.col {
			values[len(values)-1] += v.value
			continue
		}
		indices = append(indices, v.col)
		values = append(values, v.value)
		offsets[v.row+1]++
	}
	for i := 1; i < len(offsets); i++ {
		offsets[i] += offsets[i-1]
	}
	if err := ctx.Err(); err != nil {
		return zero, err
	}
	return view.NewCSR(a.Device(), a.Rows(), a.Cols(), offsets, indices, values)
}

// CSRToCSC converts storage order without transposing the logical matrix.
func CSRToCSC[T vector.Number, I view.Index](ctx context.Context, a view.CSR[T, I]) (view.CSC[T, int], error) {
	var zero view.CSC[T, int]
	if ctx == nil {
		return zero, compute.ErrInvalidContext
	}
	if err := ctx.Err(); err != nil {
		return zero, err
	}
	if err := a.ValidateStructure(); err != nil {
		return zero, err
	}
	if a.Cols() == int(^uint(0)>>1) {
		return zero, view.ErrBounds
	}
	offsets := make([]int, a.Cols()+1)
	for _, c := range a.Indices() {
		offsets[int(c)+1]++
	}
	for i := 1; i < len(offsets); i++ {
		offsets[i] += offsets[i-1]
	}
	next := append([]int(nil), offsets[:a.Cols()]...)
	indices := make([]int, a.NNZ())
	values := make([]T, a.NNZ())
	for r := 0; r < a.Rows(); r++ {
		if err := ctx.Err(); err != nil {
			return zero, err
		}
		for j := int(a.Offsets()[r]); j < int(a.Offsets()[r+1]); j++ {
			c := int(a.Indices()[j])
			k := next[c]
			next[c]++
			indices[k] = r
			values[k] = a.Values()[j]
		}
	}
	return view.NewCSC(a.Device(), a.Rows(), a.Cols(), offsets, indices, values)
}

// UpdateValues updates existing entries, never the canonical structure.
// Values must already reside on the same opened device.
func (o Operations[T]) UpdateValues(ctx context.Context, e *compute.Execution, a CSRMatrix[T], values view.Vector[T]) error {
	if err := validate(ctx, e, a, values); err != nil {
		return err
	}
	return vector.For[T]().Copy(ctx, e, a.ValuesView(), values)
}
func (o Operations[T]) UpdateValuesAsync(ctx context.Context, s *compute.Stream, a CSRMatrix[T], values view.Vector[T]) error {
	if err := validate(ctx, s.Execution(), a, values); err != nil {
		return err
	}
	return vector.For[T]().CopyAsync(ctx, s, a.ValuesView(), values)
}
