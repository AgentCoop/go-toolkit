package descriptor_test

import (
	"errors"
	"slices"
	"testing"

	"go-toolkit/compute/descriptor"
)

const maxInt = int(^uint(0) >> 1)

func TestDTypes(t *testing.T) {
	tests := []struct {
		d    descriptor.DType
		size int
		kind string
	}{
		{descriptor.Float32, 4, "float"}, {descriptor.Float64, 8, "float"},
		{descriptor.Complex64, 8, "complex"}, {descriptor.Complex128, 16, "complex"},
		{descriptor.Int8, 1, "integer"}, {descriptor.Int16, 2, "integer"},
		{descriptor.Int32, 4, "integer"}, {descriptor.Int64, 8, "integer"},
		{descriptor.Uint8, 1, "integer"}, {descriptor.Uint16, 2, "integer"},
		{descriptor.Uint32, 4, "integer"}, {descriptor.Uint64, 8, "integer"},
		{descriptor.Bool, 1, "bool"}, {0, 0, "invalid"}, {255, 0, "invalid"},
	}
	for _, tt := range tests {
		if tt.d.Size() != tt.size || tt.d.Valid() != (tt.size != 0) ||
			tt.d.IsFloat() != (tt.kind == "float") || tt.d.IsComplex() != (tt.kind == "complex") ||
			tt.d.IsInteger() != (tt.kind == "integer") || tt.d.IsBool() != (tt.kind == "bool") {
			t.Errorf("incorrect dtype metadata: %s", tt.d)
		}
	}
}

func TestShape(t *testing.T) {
	tests := []struct {
		shape descriptor.Shape
		count int
		err   error
	}{
		{nil, 1, nil}, {descriptor.Shape{2, 3, 4}, 24, nil},
		{descriptor.Shape{maxInt, maxInt, 0}, 0, nil},
		{descriptor.Shape{0, -1}, 0, descriptor.ErrInvalidShape},
		{descriptor.Shape{maxInt, 2}, 0, descriptor.ErrOverflow},
	}
	for _, tt := range tests {
		n, err := tt.shape.NumElements()
		if n != tt.count || !errors.Is(err, tt.err) {
			t.Errorf("NumElements(%v) = %d, %v, want %d, %v", tt.shape, n, err, tt.count, tt.err)
		}
	}
	strides, err := (descriptor.Shape{2, 3, 4}).ContiguousStrides()
	if err != nil || !slices.Equal(strides, []int{12, 4, 1}) {
		t.Fatalf("strides = %v, %v", strides, err)
	}
	strides, err = (descriptor.Shape{2, 0, 3}).ContiguousStrides()
	if err != nil || !slices.Equal(strides, []int{0, 3, 1}) {
		t.Fatalf("empty strides = %v, %v", strides, err)
	}
	_, err = (descriptor.Shape{0, maxInt, maxInt}).ContiguousStrides()
	if !errors.Is(err, descriptor.ErrOverflow) {
		t.Fatalf("empty stride overflow = %v", err)
	}
}

func TestStridedMetadata(t *testing.T) {
	tests := []struct {
		name        string
		shape       descriptor.Shape
		strides     []int
		bounds      descriptor.Bounds
		count, span int
		row, col    bool
	}{
		{"scalar", nil, nil, descriptor.Bounds{}, 1, 1, true, true},
		{"row", descriptor.Shape{2, 3}, []int{3, 1}, descriptor.Bounds{Min: 0, Max: 5}, 6, 6, true, false},
		{"transpose", descriptor.Shape{3, 2}, []int{1, 3}, descriptor.Bounds{Min: 0, Max: 5}, 6, 6, false, true},
		{"reverse", descriptor.Shape{3}, []int{-2}, descriptor.Bounds{Min: -4, Max: 0}, 3, 5, false, false},
		{"broadcast", descriptor.Shape{2, 3}, []int{0, 1}, descriptor.Bounds{Min: 0, Max: 2}, 6, 3, false, false},
		{"gaps", descriptor.Shape{2, 3}, []int{5, 1}, descriptor.Bounds{Min: 0, Max: 7}, 6, 8, false, false},
		{"mixed", descriptor.Shape{2, 3}, []int{-4, 2}, descriptor.Bounds{Min: -4, Max: 4}, 6, 9, false, false},
		{"singleton", descriptor.Shape{1, 3}, []int{-maxInt, 1}, descriptor.Bounds{Min: 0, Max: 2}, 3, 3, true, true},
		{"empty", descriptor.Shape{0, 3}, []int{maxInt, -maxInt}, descriptor.Bounds{Empty: true}, 0, 0, true, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, err := descriptor.NewStrided(descriptor.Float64, tt.shape, tt.strides)
			if err != nil {
				t.Fatal(err)
			}
			b, err := d.ElementBounds()
			if err != nil || b != tt.bounds {
				t.Fatalf("bounds = %+v, %v", b, err)
			}
			n, err := d.NumElements()
			if err != nil || n != tt.count {
				t.Fatalf("count = %d, %v", n, err)
			}
			span, err := d.StorageSpan()
			if err != nil || span != tt.span {
				t.Fatalf("span = %d, %v", span, err)
			}
			bytes, err := d.ByteSpan()
			if err != nil || bytes != tt.span*8 {
				t.Fatalf("bytes = %d, %v", bytes, err)
			}
			if d.IsContiguous() != tt.row || d.IsColumnMajor() != tt.col {
				t.Fatal("incorrect contiguity")
			}
		})
	}
}

func TestInvalidDescriptors(t *testing.T) {
	tests := []struct {
		d   descriptor.Descriptor
		err error
	}{
		{descriptor.Descriptor{}, descriptor.ErrInvalidDType},
		{descriptor.Descriptor{DType: descriptor.Float32}, descriptor.ErrInvalidLayout},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.Strided, Shape: descriptor.Shape{-1}, Strides: []int{1}}, descriptor.ErrInvalidShape},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.Strided, Shape: descriptor.Shape{3}}, descriptor.ErrInvalidStrides},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.Strided, Shape: descriptor.Shape{maxInt, 2}, Strides: []int{0, 0}}, descriptor.ErrOverflow},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.Strided, Shape: descriptor.Shape{3}, Strides: []int{maxInt}}, descriptor.ErrOverflow},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.Strided, Shape: descriptor.Shape{3}, Strides: []int{-maxInt}}, descriptor.ErrOverflow},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.Strided, Shape: descriptor.Shape{2}, Strides: []int{maxInt}}, descriptor.ErrOverflow},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.Strided, Shape: descriptor.Shape{2, 2}, Strides: []int{maxInt/2 + 1, maxInt/2 + 1}}, descriptor.ErrOverflow},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.Strided, Shape: descriptor.Shape{2, 2}, Strides: []int{-maxInt/2 - 1, -maxInt/2 - 2}}, descriptor.ErrOverflow},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.CSR, Shape: descriptor.Shape{3}}, descriptor.ErrInvalidShape},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.CSC, Shape: descriptor.Shape{2, 3}, Strides: []int{3, 1}}, descriptor.ErrInvalidStrides},
		{descriptor.Descriptor{DType: descriptor.Float32, Layout: descriptor.COO}, descriptor.ErrInvalidShape},
	}
	for _, tt := range tests {
		if err := tt.d.Validate(); !errors.Is(err, tt.err) {
			t.Fatalf("Validate(%+v) = %v, want %v", tt.d, err, tt.err)
		}
	}
	d, err := descriptor.NewStrided(descriptor.Float64, descriptor.Shape{2}, []int{maxInt / 8})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.ByteSpan(); !errors.Is(err, descriptor.ErrOverflow) {
		t.Fatalf("byte overflow = %v", err)
	}
}

func TestSparseAndSnapshots(t *testing.T) {
	for _, layout := range []descriptor.Layout{descriptor.COO, descriptor.CSR, descriptor.CSC, descriptor.BSR} {
		d, err := descriptor.NewSparse(descriptor.Complex128, layout, descriptor.Shape{maxInt, 2})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := d.NumElements(); !errors.Is(err, descriptor.ErrOverflow) {
			t.Fatalf("logical count = %v", err)
		}
		if _, err := d.StorageSpan(); !errors.Is(err, descriptor.ErrNotStrided) {
			t.Fatalf("sparse storage span = %v", err)
		}
		if d.IsContiguous() || d.IsColumnMajor() {
			t.Fatal("sparse classified as dense")
		}
	}
	shape, strides := descriptor.Shape{2, 3}, []int{3, 1}
	d, err := descriptor.NewStrided(descriptor.Float64, shape, strides)
	if err != nil {
		t.Fatal(err)
	}
	shape[0] = 10
	strides[0] = 100
	if d.Shape[0] != 2 || d.Strides[0] != 3 {
		t.Fatal("constructor aliases input")
	}
	copy := d.Clone()
	copy.Shape[0] = 7
	copy.Strides[0] = 17
	if d.Shape[0] != 2 || d.Strides[0] != 3 {
		t.Fatal("Clone aliases source")
	}
}

func TestSmallBoundsAgainstEnumeration(t *testing.T) {
	for n := 1; n <= 4; n++ {
		for m := 1; m <= 4; m++ {
			for i := -3; i <= 3; i++ {
				for j := -3; j <= 3; j++ {
					d, err := descriptor.NewStrided(descriptor.Int32, descriptor.Shape{n, m}, []int{i, j})
					if err != nil {
						t.Fatal(err)
					}
					lo, hi := 0, 0
					for a := 0; a < n; a++ {
						for b := 0; b < m; b++ {
							offset := a*i + b*j
							lo = min(lo, offset)
							hi = max(hi, offset)
						}
					}
					got, err := d.ElementBounds()
					if err != nil || got != (descriptor.Bounds{Min: lo, Max: hi}) {
						t.Fatalf("shape %v strides %v = %v, %v; want %d..%d", d.Shape, d.Strides, got, err, lo, hi)
					}
				}
			}
		}
	}
}
