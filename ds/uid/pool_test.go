package uid_test

import (
	"errors"
	"math"
	"sync"
	"testing"

	"go-toolkit/ds/uid"
)

func TestPoolExhaustion(t *testing.T) {
	p := uid.NewPool[uint8]()
	seen := make(map[uint8]bool)
	for i := 0; i < 255; i++ {
		id, err := p.Acquire()
		if err != nil || id == 0 || seen[id] || !p.Contains(id) {
			t.Fatalf("invalid allocation %d %v", id, err)
		}
		seen[id] = true
	}
	if p.Size() != 255 || p.Capacity() != 255 {
		t.Fatal("wrong size or capacity")
	}
	if _, err := p.Acquire(); !errors.Is(err, uid.ErrPoolExhausted) {
		t.Fatalf("expected exhaustion, got %v", err)
	}
	if !p.Release(42) || p.Release(42) || p.Contains(42) {
		t.Fatal("release failed")
	}
	if id, err := p.Acquire(); id != 42 || err != nil {
		t.Fatalf("expected 42, got %d %v", id, err)
	}
}

func TestPoolRangeAndReserve(t *testing.T) {
	type streamID uint16
	p := uid.NewPool[streamID](uid.PoolOptions[streamID]{}.WithRange(100, 102))
	if p.Capacity() != 3 || p.Reserve(99) || p.Reserve(103) || p.Reserve(0) {
		t.Fatal("invalid range")
	}
	if !p.Reserve(101) || p.Reserve(101) {
		t.Fatal("reservation failed")
	}
	for i := 0; i < 2; i++ {
		id, err := p.Acquire()
		if err != nil || id == 101 || id < 100 || id > 102 {
			t.Fatalf("bad id %d %v", id, err)
		}
	}
	for id := streamID(100); id <= 102; id++ {
		if !p.Release(id) {
			t.Fatal("release failed")
		}
	}
	if p.Size() != 0 {
		t.Fatal("pool not empty")
	}
}

func TestPoolFullUint64(t *testing.T) {
	p := uid.NewPool[uint64]()
	if p.Capacity() != math.MaxUint64 || !p.Reserve(math.MaxUint64) || !p.Reserve(1) {
		t.Fatal("uint64 boundaries")
	}
	id, err := p.Acquire()
	if err != nil || id == 0 || id == 1 || id == math.MaxUint64 {
		t.Fatalf("bad id %d %v", id, err)
	}
	if !p.Release(math.MaxUint64) || !p.Reserve(math.MaxUint64) {
		t.Fatal("max ID reuse failed")
	}
}

func TestPoolUint32(t *testing.T) {
	p := uid.NewPool[uint32]()
	if p.Capacity() != math.MaxUint32 || !p.Reserve(math.MaxUint32) || !p.Release(math.MaxUint32) {
		t.Fatal("uint32 boundaries")
	}
}

func TestPoolConcurrent(t *testing.T) {
	p := uid.NewPool[uint16]()
	const count = 2000
	ids := make(chan uint16, count)
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < count/20; j++ {
				id, err := p.Acquire()
				if err != nil {
					t.Error(err)
					return
				}
				ids <- id
			}
		}()
	}
	wg.Wait()
	close(ids)
	seen := make(map[uint16]bool)
	for id := range ids {
		if seen[id] || id == 0 {
			t.Fatalf("duplicate %d", id)
		}
		seen[id] = true
	}
	if len(seen) != count || p.Size() != count {
		t.Fatal("wrong allocation count")
	}
	for id := range seen {
		wg.Add(1)
		go func(id uint16) {
			defer wg.Done()
			if !p.Release(id) {
				t.Errorf("release %d", id)
			}
		}(id)
	}
	wg.Wait()
	if p.Size() != 0 {
		t.Fatal("pool not empty")
	}
}

func TestPoolInvalidRange(t *testing.T) {
	for _, r := range [][2]uint8{{0, 10}, {10, 9}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Error("expected panic")
				}
			}()
			uid.NewPool[uint8](uid.PoolOptions[uint8]{}.WithRange(r[0], r[1]))
		}()
	}
}

func TestPoolMixedOperations(t *testing.T) {
	p := uid.NewPool[uint8](uid.PoolOptions[uint8]{}.WithRange(1, 17))
	active := make(map[uint8]bool)
	for i := 0; i < 1000; i++ {
		id := uint8(i%17 + 1)
		if i%3 == 0 {
			if p.Reserve(id) == active[id] {
				t.Fatal("reserve mismatch")
			}
			active[id] = true
		} else if i%3 == 1 {
			if p.Release(id) != active[id] {
				t.Fatal("release mismatch")
			}
			delete(active, id)
		} else {
			n, err := p.Acquire()
			if len(active) == 17 {
				if !errors.Is(err, uid.ErrPoolExhausted) {
					t.Fatal("expected exhaustion")
				}
			} else {
				if err != nil || active[n] || n < 1 || n > 17 {
					t.Fatal("invalid allocation")
				}
				active[n] = true
			}
		}
		if p.Size() != len(active) {
			t.Fatal("size mismatch")
		}
		for n := uint8(1); n <= 17; n++ {
			if p.Contains(n) != active[n] {
				t.Fatalf("membership mismatch: %d", n)
			}
		}
	}
}
