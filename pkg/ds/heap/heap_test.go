package heap_test

import (
	"reflect"
	"testing"

	"go-toolkit/pkg/ds/heap"
)

type testItem struct {
	key int
	val string
}

func (i testItem) Key() int { return i.key }

type testInt int

func (i testInt) Key() int { return int(i) }

func TestMinHeapExtract(t *testing.T) {
	h := heap.NewMinHeap[testItem, int]()

	items := []testItem{
		{key: 5, val: "five"},
		{key: 8, val: "eight"},
		{key: 3, val: "three"},
		{key: 10, val: "ten"},
		{key: 7, val: "seven"},
	}

	// Insert all items
	for _, it := range items {
		h.Insert(it)
	}

	// Expected order of extraction (sorted ascending by key)
	expected := []int{3, 5, 7, 8, 10}

	for i, exp := range expected {
		got, ok := h.Extract()
		if !ok {
			t.Fatalf("Expected to extract value at position %d, but heap was empty", i)
		}
		if got.key != exp {
			t.Errorf("Expected extracted key %d at position %d, got %d", exp, i, got.key)
		}
	}

	// Heap should now be empty
	if size := h.Size(); size != 0 {
		t.Errorf("Expected heap to be empty after extractions, but size=%d", size)
	}
}

func TestMinHeapSize(t *testing.T) {
	h := heap.NewMinHeap[testInt, int]()
	if h.Size() != 0 {
		t.Errorf("Expected size 0, got %d", h.Size())
	}

	h.Insert(5)
	h.Insert(3)
	if h.Size() != 2 {
		t.Errorf("Expected size 2, got %d", h.Size())
	}

	h.Extract()
	if h.Size() != 1 {
		t.Errorf("Expected size 1, got %d", h.Size())
	}
}

func TestBuildMinHeap(t *testing.T) {
	arr := []testInt{7, 3, 5, 1, 9, 2}
	h := heap.NewMinHeapFromArray[testInt, int](arr)

	expectedOrder := []testInt{1, 2, 3, 5, 7, 9}
	for _, expected := range expectedOrder {
		if got, ok := h.Extract(); !ok || got != expected {
			t.Errorf("Expected %d, got %d (ok: %v)", expected, got, ok)
		}
	}
}

func TestMaxHeapExtract(t *testing.T) {
	h := heap.NewMaxHeap[testItem, int]()

	items := []testItem{
		{key: 5, val: "five"},
		{key: 8, val: "eight"},
		{key: 3, val: "three"},
		{key: 10, val: "ten"},
		{key: 7, val: "seven"},
	}

	// Insert all items
	for _, it := range items {
		h.Insert(it)
	}

	// Expected order of extraction (sorted by key desc)
	expected := []int{10, 8, 7, 5, 3}

	for i, exp := range expected {
		got, ok := h.Extract()
		if !ok {
			t.Fatalf("Expected to extract value at position %d, but heap was empty", i)
		}
		if got.key != exp {
			t.Errorf("Expected extracted key %d at position %d, got %d", exp, i, got.key)
		}
	}

	// Heap should now be empty
	if size := h.Size(); size != 0 {
		t.Errorf("Expected heap to be empty after extractions, but size=%d", size)
	}
}

func TestSingleElementHeap(t *testing.T) {
	minH := heap.NewMinHeap[testInt, int]()
	maxH := heap.NewMaxHeap[testInt, int]()

	minH.Insert(5)
	maxH.Insert(5)

	// Test Peek
	if got, ok := minH.Peek(); !ok || got != 5 {
		t.Errorf("MinHeap Peek with single element: expected 5, got %d (ok: %v)", got, ok)
	}
	if got, ok := maxH.Peek(); !ok || got != 5 {
		t.Errorf("MaxHeap Peek with single element: expected 5, got %d (ok: %v)", got, ok)
	}

	// Test Extract
	if got, ok := minH.Extract(); !ok || got != 5 {
		t.Errorf("MinHeap Extract with single element: expected 5, got %d (ok: %v)", got, ok)
	}
	if got, ok := maxH.Extract(); !ok || got != 5 {
		t.Errorf("MaxHeap Extract with single element: expected 5, got %d (ok: %v)", got, ok)
	}

	// Verify heap is now empty
	if minH.Size() != 0 {
		t.Errorf("MinHeap should be empty after extraction, got size %d", minH.Size())
	}
	if maxH.Size() != 0 {
		t.Errorf("MaxHeap should be empty after extraction, got size %d", maxH.Size())
	}
}

func TestDuplicateValues(t *testing.T) {
	minH := heap.NewMinHeap[testInt, int]()
	maxH := heap.NewMaxHeap[testInt, int]()
	elements := []testInt{3, 3, 2, 2, 5, 5}

	for _, v := range elements {
		minH.Insert(v)
		maxH.Insert(v)
	}

	// MinHeap should extract duplicates in order
	minExpected := []testInt{2, 2, 3, 3, 5, 5}
	for _, expected := range minExpected {
		if got, ok := minH.Extract(); !ok || got != expected {
			t.Errorf("MinHeap Extract with duplicates: expected %d, got %d (ok: %v)", expected, got, ok)
		}
	}

	// MaxHeap should extract duplicates in order
	maxExpected := []testInt{5, 5, 3, 3, 2, 2}
	for _, expected := range maxExpected {
		if got, ok := maxH.Extract(); !ok || got != expected {
			t.Errorf("MaxHeap Extract with duplicates: expected %d, got %d (ok: %v)", expected, got, ok)
		}
	}
}

func TestEmptyHeapOperations(t *testing.T) {
	minH := heap.NewMinHeap[testInt, int]()
	maxH := heap.NewMaxHeap[testInt, int]()

	// Test Peek on empty heap
	if _, ok := minH.Peek(); ok {
		t.Error("MinHeap Peek on empty heap should return ok=false")
	}
	if _, ok := maxH.Peek(); ok {
		t.Error("MaxHeap Peek on empty heap should return ok=false")
	}

	// Test Extract on empty heap
	if _, ok := minH.Extract(); ok {
		t.Error("MinHeap Extract on empty heap should return ok=false")
	}
	if _, ok := maxH.Extract(); ok {
		t.Error("MaxHeap Extract on empty heap should return ok=false")
	}
}

func TestMixedOperations(t *testing.T) {
	h := heap.NewMinHeap[testInt, int]()

	// Insert some values
	h.Insert(10)
	h.Insert(5)
	h.Insert(15)

	// Peek should return min (5)
	if got, ok := h.Peek(); !ok || got != 5 {
		t.Errorf("Expected 5, got %d (ok: %v)", got, ok)
	}

	// Extract min (5)
	if got, ok := h.Extract(); !ok || got != 5 {
		t.Errorf("Expected 5, got %d (ok: %v)", got, ok)
	}

	// Insert more values
	h.Insert(3)
	h.Insert(8)

	// Now min should be 3
	if got, ok := h.Peek(); !ok || got != 3 {
		t.Errorf("Expected 3, got %d (ok: %v)", got, ok)
	}

	// Extract all
	expectedOrder := []testInt{3, 8, 10, 15}
	for _, expected := range expectedOrder {
		if got, ok := h.Extract(); !ok || got != expected {
			t.Errorf("Expected %d, got %d (ok: %v)", expected, got, ok)
		}
	}

	// Should be empty now
	if h.Size() != 0 {
		t.Errorf("Expected empty heap, got size %d", h.Size())
	}
}

func TestMaxHeapToSlice(t *testing.T) {
	h := heap.NewMaxHeap[testItem, int]()
	items := []testItem{
		{key: 5, val: "five"},
		{key: 8, val: "eight"},
		{key: 3, val: "three"},
	}

	for _, item := range items {
		h.Insert(item)
	}

	slice := h.ToSlice()

	// Expected slice: root first (max), followed by the rest in heap order
	expectedKeys := []int{8, 5, 3}

	gotKeys := make([]int, len(slice))
	for i, v := range slice {
		gotKeys[i] = v.Key()
	}

	if !reflect.DeepEqual(gotKeys, expectedKeys) {
		t.Errorf("expected heap slice keys %v, got %v", expectedKeys, gotKeys)
	}
}

func TestMinHeapToSlice(t *testing.T) {
	h := heap.NewMinHeap[testItem, int]()
	items := []testItem{
		{key: 5, val: "five"},
		{key: 8, val: "eight"},
		{key: 3, val: "three"},
	}

	for _, item := range items {
		h.Insert(item)
	}

	slice := h.ToSlice()

	// Expected slice: root first (min), followed by the rest in heap order
	expectedKeys := []int{3, 8, 5}

	gotKeys := make([]int, len(slice))
	for i, v := range slice {
		gotKeys[i] = v.Key()
	}

	if !reflect.DeepEqual(gotKeys, expectedKeys) {
		t.Errorf("expected heap slice keys %v, got %v", expectedKeys, gotKeys)
	}
}
