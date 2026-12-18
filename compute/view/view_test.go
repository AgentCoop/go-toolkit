package view_test

import (
	"context"
	"errors"
	"slices"
	"strconv"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/view"
)

var ctx = context.Background()
var cpuID = device.ID{Kind: device.KindCPU, Driver: "go"}

func host(t testing.TB) (*compute.Runtime, *compute.Device, *compute.Execution) {
	t.Helper()
	r, err := compute.New(ctx, compute.Options{}.WithBackend(cpu.New()))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	d, err := r.Open(ctx, cpuID)
	if err != nil {
		t.Fatal(err)
	}
	e, err := r.Execution(d)
	if err != nil {
		t.Fatal(err)
	}
	return r, d, e
}

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}
func check(t *testing.T, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("error = %v, want %v", err, want)
	}
}
func expectIndexPanic(t *testing.T, fn func()) {
	t.Helper()
	defer func() {
		err, ok := recover().(error)
		if !ok || !errors.Is(err, view.ErrIndex) {
			t.Errorf("expected ErrIndex panic, got %v", err)
		}
	}()
	fn()
}

func TestScalarTypes(t *testing.T) {
	type namedFloat float64
	type namedComplex complex128
	if view.DTypeOf[namedFloat]() != descriptor.Float64 || view.DTypeOf[namedComplex]() != descriptor.Complex128 ||
		view.DTypeOf[bool]() != descriptor.Bool || view.DTypeOf[uint16]() != descriptor.Uint16 ||
		view.DTypeOf[int8]() != descriptor.Int8 || view.DTypeOf[float32]() != descriptor.Float32 {
		t.Fatal("incorrect scalar dtype mapping")
	}
	wantInt, wantUint := descriptor.Int64, descriptor.Uint64
	if strconv.IntSize == 32 {
		wantInt, wantUint = descriptor.Int32, descriptor.Uint32
	}
	if view.DTypeOf[int]() != wantInt || view.DTypeOf[uint]() != wantUint {
		t.Fatal("incorrect native integer width")
	}
}

func TestVectorBorrowAndSlice(t *testing.T) {
	_, dev, exec := host(t)
	data := []float64{1, 2, 3, 4, 5, 6}
	v := must(view.NewVector(dev, data))
	if !v.Valid() || v.Len() != 6 || v.Stride() != 1 || v.NumElements() != 6 || v.Device() != dev {
		t.Fatal("vector metadata")
	}
	check(t, v.ValidateFor(exec), nil)
	v.Set(1, 20)
	if data[1] != 20 || v.At(1) != 20 {
		t.Fatal("vector did not borrow storage")
	}
	s := must(v.SliceStep(1, 6, 2))
	if s.Len() != 3 || s.Stride() != 2 || s.At(0) != 20 || s.At(1) != 4 || s.At(2) != 6 {
		t.Fatal("incorrect stepped slice")
	}
	if _, ok := s.ContiguousData(); ok {
		t.Fatal("non-contiguous slice exposed as contiguous")
	}
	reversed := must(s.Reverse())
	if reversed.Stride() != -2 || reversed.At(0) != 6 || reversed.At(2) != 20 {
		t.Fatal("incorrect reverse")
	}
	reversed.Set(1, 40)
	if data[3] != 40 {
		t.Fatal("reversed view copied data")
	}
	sub := must(v.Slice(2, 5))
	dataSub, ok := sub.ContiguousData()
	if !ok || len(dataSub) != 3 || cap(dataSub) != 3 || &dataSub[0] != &data[2] {
		t.Fatal("incorrect contiguous slice")
	}
	raw, off := sub.HostStorage()
	if off != 2 || len(raw) != len(data) || cap(raw) != len(data) {
		t.Fatal("incorrect borrowed storage")
	}
	meta := v.Descriptor()
	meta.Shape[0] = 100
	meta.Strides[0] = 100
	if v.Len() != 6 || v.Stride() != 1 {
		t.Fatal("view metadata is mutable through Descriptor")
	}
	expectIndexPanic(t, func() { v.At(-1) })
	expectIndexPanic(t, func() { v.Set(v.Len(), 0) })
	_, err := v.SliceStep(0, 6, 0)
	check(t, err, view.ErrIndex)
}

func TestMatrixTransforms(t *testing.T) {
	_, dev, _ := host(t)
	data := []float64{1, 2, 3, 4, 5, 6}
	m := must(view.NewMatrix(dev, data, 2, 3))
	if m.Rows() != 2 || m.Cols() != 3 || m.At(1, 2) != 6 || !m.IsContiguous() {
		t.Fatal("matrix metadata")
	}
	tr := m.Transpose()
	if tr.Rows() != 3 || tr.Cols() != 2 || tr.At(2, 1) != 6 || tr.IsContiguous() || !tr.IsColumnMajor() {
		t.Fatal("transpose")
	}
	tr.Set(1, 0, 20)
	if m.At(0, 1) != 20 || data[1] != 20 {
		t.Fatal("transpose copied")
	}
	row := must(m.Row(1))
	col := must(m.Col(1))
	if row.Len() != 3 || row.At(2) != 6 || col.Len() != 2 || col.Stride() != 3 || col.At(0) != 20 || col.At(1) != 5 {
		t.Fatal("row/column view")
	}
	sub := must(m.Submatrix(0, 2, 1, 3))
	if sub.Rows() != 2 || sub.Cols() != 2 || sub.At(0, 0) != 20 || sub.At(1, 1) != 6 || sub.IsContiguous() {
		t.Fatal("submatrix")
	}
	col.Set(1, 50)
	if sub.At(1, 0) != 50 {
		t.Fatal("column did not borrow")
	}
	expectIndexPanic(t, func() { m.At(0, 3) })
	_, err := m.Row(2)
	check(t, err, view.ErrIndex)
	_, err = m.Col(-1)
	check(t, err, view.ErrIndex)
}

func TestDenseViews(t *testing.T) {
	_, dev, _ := host(t)
	data := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	d := must(view.NewDense(dev, data, descriptor.Shape{2, 2, 3}))
	p := must(d.Permute(2, 0, 1))
	if !slices.Equal(p.Shape(), descriptor.Shape{3, 2, 2}) || p.At(2, 1, 1) != 11 {
		t.Fatal("permutation")
	}
	s := must(p.Slice(0, 0, 3, 2))
	if s.At(1, 1, 1) != 11 || s.Shape()[0] != 2 {
		t.Fatal("dense slice")
	}
	reverse := must(p.Reverse(2))
	if reverse.At(2, 1, 0) != 11 {
		t.Fatal("dense reverse")
	}
	r := must(d.Reshape(descriptor.Shape{3, 4}))
	if r.At(2, 3) != 11 {
		t.Fatal("reshape")
	}
	r.Set(99, 2, 3)
	if data[11] != 99 {
		t.Fatal("reshape copied")
	}
	_, err := p.Reshape(descriptor.Shape{12})
	check(t, err, view.ErrNotContiguous)
	_, err = d.Reshape(descriptor.Shape{11})
	check(t, err, descriptor.ErrInvalidShape)
	_, err = d.Permute(0, 0, 1)
	check(t, err, view.ErrIndex)
	_, err = d.AsMatrix()
	check(t, err, view.ErrRank)
	expectIndexPanic(t, func() { d.At(0, 0) })
	scalar := must(view.NewDense(dev, []float64{2}, nil))
	if scalar.Rank() != 0 || scalar.At() != 2 || scalar.NumElements() != 1 {
		t.Fatal("scalar")
	}
	scalar.Set(3)
	if scalar.At() != 3 {
		t.Fatal("scalar set")
	}
}

func TestBoundsAndEmpty(t *testing.T) {
	_, dev, _ := host(t)
	maxInt := int(^uint(0) >> 1)
	data := []int{1, 2, 3}
	_, err := view.NewStridedVector(dev, data, 0, 3, -1)
	check(t, err, view.ErrBounds)
	_, err = view.NewStridedVector(dev, data, 2, 2, 1)
	check(t, err, view.ErrBounds)
	_, err = view.NewStridedVector(dev, data, -1, 0, 1)
	check(t, err, view.ErrBounds)
	_, err = view.NewStridedVector(dev, data, 4, 0, 1)
	check(t, err, view.ErrBounds)
	_, err = view.NewStridedVector(dev, data, 0, 3, maxInt)
	check(t, err, descriptor.ErrOverflow)
	reversed := must(view.NewStridedVector(dev, data, 2, 3, -1))
	if reversed.At(0) != 3 || reversed.At(2) != 1 {
		t.Fatal("negative stride")
	}
	empty := must(reversed.Slice(3, 3))
	if empty.Len() != 0 || !empty.Valid() {
		t.Fatal("empty reversed slice")
	}
	raw, ok := empty.ContiguousData()
	if !ok || len(raw) != 0 {
		t.Fatal("empty contiguous slice")
	}
	emptyMatrix := must(view.NewStridedMatrix(dev, []int(nil), 0, 3, 0, maxInt, -maxInt))
	emptyRow := must(emptyMatrix.Row(2))
	if emptyRow.Len() != 0 {
		t.Fatal("empty row")
	}
	sub := must(emptyMatrix.Submatrix(2, 3, 0, 0))
	if sub.Rows() != 1 || sub.Cols() != 0 {
		t.Fatal("empty submatrix")
	}
	emptyCol := must(emptyMatrix.Transpose().Col(2))
	if emptyCol.Len() != 0 {
		t.Fatal("empty column")
	}

	d := must(descriptor.NewStrided(descriptor.Float64, descriptor.Shape{3}, []int{1}))
	_, err = view.FromDescriptor(dev, data, 0, d)
	check(t, err, view.ErrTypeMismatch)
	sparse := must(descriptor.NewSparse(descriptor.Int64, descriptor.CSR, descriptor.Shape{2, 2}))
	_, err = view.FromDescriptor(dev, []int64{1}, 0, sparse)
	check(t, err, descriptor.ErrNotStrided)
	d = must(descriptor.NewContiguous(descriptor.Float64, descriptor.Shape{3}))
	bound := must(view.FromDescriptor(dev, []float64{1, 2, 3}, 0, d))
	d.Shape[0] = 100
	if bound.Shape()[0] != 3 {
		t.Fatal("constructor aliases descriptor")
	}
}

func TestAliasAndSelfOverlap(t *testing.T) {
	_, dev, _ := host(t)
	data := []float64{0, 1, 2, 3, 4, 5, 6, 7}
	a := must(view.NewVector(dev, data[0:4]))
	exact := must(view.NewStridedVector(dev, data[1:4], 0, 3, 1))
	sub := must(a.Slice(1, 4))
	partial := must(view.NewVector(dev, data[3:7]))
	disjoint := must(view.NewVector(dev, data[4:]))
	if exact.Alias(sub) != view.ExactAlias || a.Alias(partial) != view.MayOverlap || a.Alias(disjoint) != view.Disjoint {
		t.Fatal("alias across subslices")
	}
	rev := must(a.Reverse())
	if a.Alias(rev) != view.MayOverlap || a.MaySelfOverlap() || rev.MaySelfOverlap() {
		t.Fatal("reverse alias")
	}
	even := must(view.NewStridedVector(dev, data, 0, 4, 2))
	odd := must(view.NewStridedVector(dev, data, 1, 4, 2))
	if even.Alias(odd) != view.MayOverlap {
		t.Fatal("interleaved range must be conservatively overlapping")
	}
	broadcast := must(view.NewStridedVector(dev, data, 0, 5, 0))
	if !broadcast.MaySelfOverlap() {
		t.Fatal("broadcast overlap")
	}
	single := must(view.NewStridedVector(dev, data, 2, 1, 0))
	single2 := must(view.NewStridedVector(dev, data[2:], 0, 1, 10))
	if single.Alias(single2) != view.ExactAlias || single.MaySelfOverlap() {
		t.Fatal("singleton alias")
	}
	empty := must(a.Slice(0, 0))
	if empty.Alias(a) != view.Disjoint || empty.MaySelfOverlap() {
		t.Fatal("empty alias")
	}

	overlap := must(view.NewStridedMatrix(dev, data, 0, 2, 3, 2, 1))
	noOverlap := must(view.NewStridedMatrix(dev, data, 0, 2, 3, 3, 1))
	// Interleaved strides with overlapping axis spans but no colliding addresses.
	interleaved := must(view.NewStridedMatrix(dev, data, 0, 2, 2, 2, 3))
	if !overlap.MaySelfOverlap() || noOverlap.MaySelfOverlap() || interleaved.MaySelfOverlap() {
		t.Fatal("matrix self overlap")
	}
	dense := must(view.NewStrided(dev, data, 0, descriptor.Shape{2, 2, 2}, []int{4, 2, 1}))
	if dense.MaySelfOverlap() {
		t.Fatal("contiguous rank-three overlap")
	}
}

// Exhaustively compare the exact rank-two self-overlap test against small
// enumerated address sets (including reversed and broadcast axes).
func TestMatrixSelfOverlapExhaustive(t *testing.T) {
	_, dev, _ := host(t)
	data := make([]int, 64)
	for rows := 1; rows <= 4; rows++ {
		for cols := 1; cols <= 4; cols++ {
			for rs := -4; rs <= 4; rs++ {
				for cs := -4; cs <= 4; cs++ {
					m := must(view.NewStridedMatrix(dev, data, 32, rows, cols, rs, cs))
					seen := map[int]bool{}
					overlap := false
					for i := 0; i < rows; i++ {
						for j := 0; j < cols; j++ {
							p := 32 + i*rs + j*cs
							if seen[p] {
								overlap = true
							}
							seen[p] = true
						}
					}
					if m.MaySelfOverlap() != overlap {
						t.Fatalf("%dx%d stride [%d,%d], overlap=%v", rows, cols, rs, cs, overlap)
					}
				}
			}
		}
	}
}

type gpuProvider struct{}

func (gpuProvider) Name() string                                    { return "mock" }
func (gpuProvider) Kind() device.Kind                               { return device.KindCUDA }
func (gpuProvider) Discover(context.Context) ([]device.Info, error) { return nil, nil }
func (gpuProvider) Open(_ context.Context, id device.ID) (backend.Device, error) {
	return mockDevice{device.Info{ID: id}}, nil
}

type mockDevice struct{ info device.Info }

func (m mockDevice) Info() device.Info { return m.info }
func (mockDevice) Close() error        { return nil }

func TestExplicitPlacement(t *testing.T) {
	r1, d1, e1 := host(t)
	_, _, e2 := host(t)
	v := must(view.NewVector(d1, []float64{1, 2}))
	check(t, v.ValidateFor(e1), nil)
	check(t, v.ValidateFor(e2), view.ErrDeviceMismatch)
	check(t, v.ValidateFor(nil), view.ErrDeviceMismatch)
	d3 := must(r1.Open(ctx, cpuID))
	e3 := must(r1.Execution(d3))
	check(t, v.ValidateFor(e3), view.ErrDeviceMismatch)
	copy := *d1
	_, err := view.NewVector(&copy, []float64{1})
	check(t, err, compute.ErrForeignDevice)
	_, err = view.NewVector[float64](nil, nil)
	check(t, err, view.ErrDeviceMismatch)
	rg := must(compute.New(ctx, compute.Options{}.WithBackend(gpuProvider{})))
	defer rg.Close()
	gpu := must(rg.Open(ctx, device.ID{Kind: device.KindCUDA, Driver: "mock"}))
	_, err = view.NewVector(gpu, []float64{1})
	check(t, err, view.ErrUnsupportedDevice)
	check(t, r1.Close(), nil)
	check(t, v.ValidateFor(e1), compute.ErrClosed)
	_, err = view.NewVector(d1, []float64{1})
	check(t, err, compute.ErrClosed)
	// Ordinary host data remains readable and sliceable after runtime close.
	if v.At(1) != 2 || must(v.Slice(0, 1)).At(0) != 1 {
		t.Fatal("host data lifetime coupled to runtime")
	}
}
