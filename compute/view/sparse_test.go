package view_test

import (
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/view"
	"testing"
)

func TestSparseViews(t *testing.T) {
	_, dev, exec := host(t)
	values := []complex128{1 + 2i, 3, 4, 5}
	offsets := []int32{0, 2, 2, 4}
	indices := []int32{0, 3, 1, 2}
	csr := must(view.NewCSR(dev, 3, 4, offsets, indices, values))
	if !csr.Valid() || csr.Rows() != 3 || csr.Cols() != 4 || csr.NNZ() != 4 || csr.Descriptor().Layout != descriptor.CSR || csr.Descriptor().DType != descriptor.Complex128 {
		t.Fatal("CSR metadata")
	}
	check(t, csr.ValidateFor(exec), nil)
	csr.Values()[0] = 6 + 7i
	if values[0] != 6+7i || &csr.Offsets()[0] != &offsets[0] || &csr.Indices()[0] != &indices[0] {
		t.Fatal("CSR copied storage")
	}
	csc := must(view.NewCSC(dev, 4, 3, offsets, indices, values))
	if csc.Rows() != 4 || csc.Cols() != 3 || csc.Descriptor().Layout != descriptor.CSC {
		t.Fatal("CSC metadata")
	}
	coo := must(view.NewCOO(dev, 3, 4, []uint32{2, 0, 2}, []uint32{1, 3, 1}, []float64{1, 2, 3}))
	if coo.NNZ() != 3 || coo.RowIndices()[2] != 2 || coo.ColIndices()[2] != 1 || coo.Descriptor().Layout != descriptor.COO {
		t.Fatal("COO metadata")
	}
	// Structural mutation is forbidden while borrowed. Revalidation detects
	// corruption if a caller has violated that contract.
	indices[1] = 0
	check(t, csr.ValidateStructure(), view.ErrInvalidStructure)
}

func TestSparseValidation(t *testing.T) {
	_, dev, _ := host(t)
	tests := []struct {
		name             string
		offsets, indices []int
		values           []float64
	}{
		{"missing offset", []int{0, 1}, []int{0}, []float64{1}},
		{"nonzero first", []int{1, 1, 1}, []int{0}, []float64{1}},
		{"decreasing", []int{0, 2, 1}, []int{0, 1}, []float64{1, 2}},
		{"negative", []int{0, -1, 1}, []int{0}, []float64{1}},
		{"oversized", []int{0, 2, 2}, []int{0}, []float64{1}},
		{"final short", []int{0, 0, 0}, []int{0}, []float64{1}},
		{"out of range", []int{0, 1, 1}, []int{3}, []float64{1}},
		{"negative index", []int{0, 1, 1}, []int{-1}, []float64{1}},
		{"duplicate", []int{0, 2, 2}, []int{1, 1}, []float64{1, 2}},
		{"unsorted", []int{0, 2, 2}, []int{2, 1}, []float64{1, 2}},
		{"value length", []int{0, 1, 1}, []int{0}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := view.NewCSR(dev, 2, 3, tt.offsets, tt.indices, tt.values)
			check(t, err, view.ErrInvalidStructure)
		})
	}
	_, err := view.NewCSC(dev, 2, 2, []uint64{0, 1, 1}, []uint64{^uint64(0)}, []float64{1})
	check(t, err, view.ErrInvalidStructure)
	_, err = view.NewCSR(dev, 1, 1, []uint64{0, ^uint64(0)}, []uint64{0}, []float64{1})
	check(t, err, view.ErrInvalidStructure)
	_, err = view.NewCOO(dev, 1, 1, []int{-1}, []int{0}, []float64{1})
	check(t, err, view.ErrInvalidStructure)
	_, err = view.NewCOO(dev, 1, 1, []int{0}, []int{}, []float64{1})
	check(t, err, view.ErrInvalidStructure)
	empty := must(view.NewCSR(dev, 0, 4, []int{0}, []int(nil), []float64(nil)))
	if empty.NNZ() != 0 || empty.Rows() != 0 {
		t.Fatal("empty CSR")
	}
	_, err = view.NewCSR(dev, int(^uint(0)>>1), 1, []int{0}, []int(nil), []float64(nil))
	check(t, err, view.ErrInvalidStructure)
	_, err = view.NewCSR(dev, -1, 1, []int{0}, []int(nil), []float64(nil))
	check(t, err, descriptor.ErrInvalidShape)
}

func TestSparseStructureMustNotAliasValues(t *testing.T) {
	_, dev, _ := host(t)
	backing := []int{0, 1}
	_, err := view.NewCSR(dev, 1, 1, backing, []int{0}, backing[:1])
	check(t, err, view.ErrInvalidStructure)
	_, err = view.NewCOO(dev, 1, 1, backing[:1], []int{0}, backing[:1])
	check(t, err, view.ErrInvalidStructure)
	_, err = view.NewCSC(dev, 1, 1, []int{0, 1}, backing[:1], backing[:1])
	check(t, err, view.ErrInvalidStructure)
}

func TestSparseTransposeAndSegments(t *testing.T) {
	_, dev, _ := host(t)
	csr := must(view.NewCSR(dev, 3, 4, []int{0, 2, 2, 3}, []int{0, 3, 1}, []float64{1, 2, 3}))
	indices, vals, err := csr.Row(0)
	if err != nil || len(indices) != 2 || indices[1] != 3 || vals[1] != 2 || cap(vals) != 2 {
		t.Fatalf("row metadata: %v, %v, %v", indices, vals, err)
	}
	indices, vals, err = csr.Row(1)
	if err != nil || len(indices) != 0 || len(vals) != 0 {
		t.Fatal("empty row")
	}
	csc := csr.Transpose()
	if csc.Rows() != 4 || csc.Cols() != 3 || csc.Descriptor().Layout != descriptor.CSC {
		t.Fatal("CSR transpose shape/layout")
	}
	check(t, csc.ValidateStructure(), nil)
	indices, vals, err = csc.Col(2)
	if err != nil || len(indices) != 1 || indices[0] != 1 || vals[0] != 3 {
		t.Fatal("column values")
	}
	vals[0] = 100
	if csr.Values()[2] != 100 || csc.Transpose().Values()[2] != 100 {
		t.Fatal("sparse transpose copied values")
	}
	_, _, err = csc.Col(3)
	check(t, err, view.ErrIndex)
	coo := must(view.NewCOO(dev, 3, 4, []int{2}, []int{1}, []float64{8}))
	ct := coo.Transpose()
	if ct.Rows() != 4 || ct.Cols() != 3 || ct.RowIndices()[0] != 1 || ct.ColIndices()[0] != 2 {
		t.Fatal("COO transpose")
	}
	ct.Values()[0] = 9
	if coo.Values()[0] != 9 {
		t.Fatal("COO transpose copied values")
	}
}
