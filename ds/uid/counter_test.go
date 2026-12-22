package uid_test

import (
	"errors"
	"math"
	"sync"
	"testing"

	"go-toolkit/ds/uid"
)

func checkCounter[T uid.CounterType](t *testing.T) {
	t.Helper()
	c := uid.NewCounter[T]()
	if c.Value() != 0 {
		t.Fatal("initial sentinel")
	}
	for i := 1; i <= 100; i++ {
		if c.Next() != T(i) {
			t.Fatal("sequence mismatch")
		}
	}
	max := uint64(^T(0))
	c = uid.NewCounter[T](uid.CounterOptions{}.WithInitialValue(max - 1))
	if c.Next() != T(max) || c.Next() != 1 || c.Value() != 1 {
		t.Fatal("wrap mismatch")
	}
	c = uid.NewCounter[T](uid.CounterOptions{}.WithRandSeed())
	if c.Value() == 0 {
		t.Fatal("zero random seed")
	}
}

func TestCounterTypes(t *testing.T) {
	type named uint16
	checkCounter[uint8](t)
	checkCounter[uint16](t)
	checkCounter[uint32](t)
	checkCounter[uint64](t)
	checkCounter[uint](t)
	checkCounter[uintptr](t)
	checkCounter[named](t)
}

func TestCounterRangeAndAdvance(t *testing.T) {
	c := uid.NewCounter[uint8](uid.CounterOptions{}.WithRange(10, 12))
	if c.Advance(0) != 0 || c.Advance(4) != 10 || c.Advance(2) != 12 || c.Next() != 10 {
		t.Fatal("advance range")
	}
	if v, e := c.TryAdvance(2); v != 12 || e != nil {
		t.Fatal(v, e)
	}
	if _, e := c.TryNext(); !errors.Is(e, uid.ErrCounterExhausted) || c.Value() != 12 {
		t.Fatal("exhaustion")
	}
	c64 := uid.NewCounter[uint64]()
	if c64.Advance(math.MaxUint64) != math.MaxUint64 || c64.Advance(math.MaxUint64) != math.MaxUint64 || c64.Next() != 1 {
		t.Fatal("full range advance")
	}
	c64 = uid.NewCounter[uint64](uid.CounterOptions{}.WithRange(math.MaxUint64-1, math.MaxUint64))
	if v, e := c64.TryAdvance(2); v != math.MaxUint64 || e != nil {
		t.Fatal(v, e)
	}
	if c64.Next() != math.MaxUint64-1 {
		t.Fatal("max range wrap")
	}
	if _, e := uid.NewCounterChecked[uint8](uid.CounterOptions{}.WithRange(1, 256)); !errors.Is(e, uid.ErrInvalidRange) {
		t.Fatal(e)
	}
	if _, e := uid.NewCounterChecked[uint8](uid.CounterOptions{}.WithRange(3, 5), uid.CounterOptions{}.WithInitialValue(2)); !errors.Is(e, uid.ErrInvalidRange) {
		t.Fatal(e)
	}
}

func TestCounterConcurrent(t *testing.T) {
	c := uid.NewCounter[uint32]()
	const workers, iterations = 20, 500
	var wg sync.WaitGroup
	out := make(chan uint32, workers*iterations)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < iterations; j++ {
				out <- c.Next()
			}
		}()
	}
	wg.Wait()
	close(out)
	seen := make(map[uint32]bool)
	for id := range out {
		if id == 0 || seen[id] {
			t.Fatalf("duplicate %d", id)
		}
		seen[id] = true
	}
	if len(seen) != workers*iterations || c.Value() != workers*iterations {
		t.Fatal("wrong counter total")
	}
}

func TestCounterConcurrentWrapping(t *testing.T) {
	c := uid.NewCounter[uint8](uid.CounterOptions{}.WithRange(1, 3), uid.CounterOptions{}.WithInitialValue(3))
	var wg sync.WaitGroup
	const workers, iterations = 12, 3000
	out := make(chan uint8, workers*iterations)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < iterations; j++ {
				out <- c.Next()
				if c.Value() == 0 {
					t.Error("transient zero")
				}
			}
		}()
	}
	wg.Wait()
	close(out)
	var counts [4]int
	for v := range out {
		counts[v]++
	}
	for i := 1; i <= 3; i++ {
		if counts[i] != workers*iterations/3 {
			t.Fatal(counts)
		}
	}
	if c.Value() != 3 {
		t.Fatal("wrong final value")
	}
}

func BenchmarkCounterNextParallel(b *testing.B) {
	c := uid.NewCounter[uint64]()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			c.Next()
		}
	})
}
