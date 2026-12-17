package set_test

import (
	"go-toolkit/ds/set"
	"sync"
	"testing"
)

type wrapped struct{ values []int }

func (w wrapped) ToSlice() []int { return append([]int(nil), w.values...) }

func TestSetInterfaceAndConcurrentAcquire(t *testing.T) {
	a := set.NewFromSlice([]int{1, 2, 3})
	b := wrapped{[]int{2, 3, 4}}
	if a.Union(b).Size() != 4 || a.Intersection(b).Size() != 2 || a.Difference(b).Size() != 1 {
		t.Fatal("wrong set algebra")
	}
	if a.Intersection(a).Size() != 3 || a.Difference(a).Size() != 0 {
		t.Fatal("self operation")
	}
	var wg sync.WaitGroup
	ids := make(chan int, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if n, ok := a.Acquire(func(int) bool { return true }); ok {
				ids <- n
			}
		}()
	}
	wg.Wait()
	close(ids)
	seen := map[int]bool{}
	for n := range ids {
		if seen[n] {
			t.Fatal("duplicate acquisition")
		}
		seen[n] = true
	}
	if len(seen) != 3 || a.Size() != 0 {
		t.Fatal(seen)
	}
}

func TestZeroValueSet(t *testing.T) {
	var s set.Set[int]
	s.Add(1)
	if !s.Contains(1) || s.Size() != 1 {
		t.Fatal("zero value set")
	}
}
