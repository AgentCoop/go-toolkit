package heap

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

type testEntry struct{ priority, id int }

func (e testEntry) Key() int { return e.priority }

func TestStableOrdering(t *testing.T) {
	for _, h := range []Indexed[testEntry]{NewMinHeap[testEntry, int](), NewMaxHeap[testEntry, int](), New(func(a, b testEntry) bool { return a.priority > b.priority })} {
		for i := range 20 {
			h.Insert(testEntry{1, i})
		}
		for i := range 20 {
			e, ok := h.Extract()
			if !ok || e.id != i {
				t.Fatalf("expected %d, got %+v %v", i, e, ok)
			}
		}
	}
}

func TestSnapshotsAndInputOwnership(t *testing.T) {
	items := []testEntry{{5, 0}, {8, 1}, {3, 2}, {1, 3}, {8, 4}, {2, 5}}
	original := slices.Clone(items)
	minH := NewMinHeapFromArray[testEntry, int](items)
	maxH := NewMaxHeapFromArray[testEntry, int](items)
	if !slices.Equal(items, original) {
		t.Fatal("constructor mutated input")
	}
	items[0] = testEntry{999, 999}
	wantMin := []testEntry{{1, 3}, {2, 5}, {3, 2}, {5, 0}, {8, 1}, {8, 4}}
	wantMax := []testEntry{{8, 1}, {8, 4}, {5, 0}, {3, 2}, {2, 5}, {1, 3}}
	if got := minH.ToSortedSlice(); !slices.Equal(got, wantMin) {
		t.Fatal(got)
	}
	if got := maxH.ToSortedSlice(); !slices.Equal(got, wantMax) {
		t.Fatal(got)
	}
	snapshot := minH.ToSlice()
	snapshot[0] = testEntry{999, 999}
	if e, _ := minH.Peek(); e != wantMin[0] {
		t.Fatal(e)
	}
	if minH.Size() != 6 || maxH.Size() != 6 {
		t.Fatal("snapshot mutated heap")
	}
}
func TestHandles(t *testing.T) {
	h := New(func(a, b int) bool { return a < b })
	p := h.Push(5)
	q := h.Push(5)
	r := h.Push(10)
	foreign := New(func(a, b int) bool { return a < b }).Push(1)
	if h.Contains(foreign) || h.Contains(nil) || h.Update(foreign, 0) || h.Fix(foreign) {
		t.Fatal("accepted invalid handle")
	}
	if _, ok := h.Remove(foreign); ok {
		t.Fatal("removed foreign entry")
	}
	if !h.Update(r, 1) {
		t.Fatal("update failed")
	}
	if v, _ := h.Extract(); v != 1 || h.Contains(r) {
		t.Fatal(v)
	}
	if !h.Update(p, 20) {
		t.Fatal("update failed")
	}
	if v, ok := h.Remove(q); !ok || v != 5 || h.Contains(q) {
		t.Fatal(v, ok)
	}
	if v, _ := h.Peek(); v != 20 {
		t.Fatal(v)
	}
	if !h.Contains(p) {
		t.Fatal("valid handle lost")
	}
	if got := h.ToSortedSlice(); !slices.Equal(got, []int{20}) || !h.Contains(p) {
		t.Fatal("snapshot damaged handle")
	}
	h.Reset([]int{4, 2, 3})
	if h.Contains(p) || h.Fix(p) {
		t.Fatal("reset did not invalidate handle")
	}
	p = h.Push(0)
	h.Clear()
	if h.Size() != 0 || h.Contains(p) {
		t.Fatal("clear failed")
	}
}
func TestFixAndRetention(t *testing.T) {
	h := New(func(a, b *int) bool { return *a < *b })
	a, b, c := 1, 2, 3
	p := h.Push(&a)
	h.Push(&b)
	q := h.Push(&c)
	c = 0
	if !h.Fix(q) {
		t.Fatal("fix failed")
	}
	if v, _ := h.Peek(); v != &c {
		t.Fatal("upward fix failed")
	}
	c = 4
	h.Fix(q)
	if v, _ := h.Peek(); v != &a {
		t.Fatal("downward fix failed")
	}
	if _, ok := h.Remove(p); !ok {
		t.Fatal("remove failed")
	}
	backing := h.array[:cap(h.array)]
	for _, e := range backing[len(h.array):] {
		if e.value != nil || e.handle != nil {
			t.Fatal("retained reference")
		}
	}
}

type floatItem float64

func (f floatItem) Key() float64 { return float64(f) }
func TestFloatNaNOrdering(t *testing.T) {
	h := NewMinHeap[floatItem, float64]()
	h.Insert(2)
	h.Insert(floatItem(math.NaN()))
	h.Insert(1)
	v, _ := h.Extract()
	if !math.IsNaN(float64(v)) {
		t.Fatal(v)
	}
	v, _ = h.Extract()
	if v != 1 {
		t.Fatal(v)
	}
}

func TestRandomizedIndexedHeap(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	h := New(func(a, b testEntry) bool { return a.priority < b.priority })
	live := map[int]*Handle[testEntry]{}
	values := map[int]testEntry{}
	for i := range 5000 {
		switch rng.Intn(4) {
		case 0:
			v := testEntry{rng.Intn(10), i}
			live[i] = h.Push(v)
			values[i] = v
		case 1:
			for id, p := range live {
				v := testEntry{rng.Intn(10), id}
				if !h.Update(p, v) {
					t.Fatal("update")
				}
				values[id] = v
				break
			}
		case 2:
			for id, p := range live {
				v, ok := h.Remove(p)
				if !ok || v != values[id] {
					t.Fatal("remove")
				}
				delete(live, id)
				delete(values, id)
				break
			}
		case 3:
			var want testEntry
			found := false
			for _, v := range values {
				if !found || v.priority < want.priority || (v.priority == want.priority && v.id < want.id) {
					want = v
					found = true
				}
			}
			got, ok := h.Extract()
			if ok != found || (ok && got != want) {
				t.Fatalf("extract got %v want %v", got, want)
			}
			if ok {
				delete(live, got.id)
				delete(values, got.id)
			}
		}
		if h.Size() != len(live) {
			t.Fatal("size mismatch")
		}
		for _, p := range live {
			if !h.Contains(p) {
				t.Fatal("lost handle")
			}
		}
	}
}

func BenchmarkHeapInsertExtract(b *testing.B) {
	h := New(func(a, b int) bool { return a < b })
	b.ReportAllocs()
	for b.Loop() {
		for i := 1023; i >= 0; i-- {
			h.Insert(i)
		}
		for h.Size() > 0 {
			h.Extract()
		}
	}
}
