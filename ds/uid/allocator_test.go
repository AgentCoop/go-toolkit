package uid_test

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"reflect"
	"testing"
	"time"

	"go-toolkit/ds/uid"
)

func TestAllocationStrategies(t *testing.T) {
	o := uid.PoolOptions[uint64]{}
	for _, strategy := range []uid.AllocationStrategy{uid.Sequential, uid.RoundRobin} {
		p := uid.NewPool[uint64](o.WithRange(math.MaxUint64-3, math.MaxUint64), o.WithStrategy(strategy))
		if !p.Reserve(math.MaxUint64 - 2) {
			t.Fatal("reserve")
		}
		a, _ := p.Acquire()
		b, _ := p.Acquire()
		if a != math.MaxUint64-3 || b != math.MaxUint64-1 {
			t.Fatal(a, b)
		}
		p.Release(a)
		c, _ := p.Acquire()
		want := a
		if strategy == uid.RoundRobin {
			want = math.MaxUint64
		}
		if c != want {
			t.Fatal(c, want)
		}
		d, _ := p.Acquire()
		if strategy == uid.RoundRobin && d != a {
			t.Fatal("round-robin wrap", d)
		}
	}
}

func TestLeaseReuse(t *testing.T) {
	o := uid.PoolOptions[uint8]{}
	p := uid.NewPool[uint8](o.WithRange(10, 10))
	q := uid.NewPool[uint8](o.WithRange(10, 10))
	a, e := p.AcquireLease()
	if e != nil || !p.ContainsLease(a) || q.ReleaseLease(a) || !p.ReleaseLease(a) {
		t.Fatal("first lease")
	}
	b, e := p.ReserveLease(10)
	if e != nil || a.ID != b.ID || a.Generation == b.Generation || p.ContainsLease(a) || p.ReleaseLease(a) || !p.ContainsLease(b) {
		t.Fatal("stale lease")
	}
	if !p.ReleaseLease(b) || p.ReleaseLease(b) {
		t.Fatal("release token")
	}
}

func TestRetire(t *testing.T) {
	o := uid.PoolOptions[uint8]{}
	p := uid.NewPool[uint8](o.WithRange(1, 2), o.WithReusePolicy(uid.RetireReleased))
	for i := 0; i < 2; i++ {
		l, e := p.AcquireLease()
		if e != nil || !p.ReleaseLease(l) || !p.IsRetired(l.ID) || p.Reserve(l.ID) {
			t.Fatal("retirement")
		}
	}
	s := p.Snapshot()
	if s.Retired != 2 || s.Allocated != 0 || s.Available != 0 || s.Capacity != 2 {
		t.Fatal(s)
	}
	if _, e := p.AcquireContext(context.Background()); !errors.Is(e, uid.ErrPoolExhausted) {
		t.Fatal(e)
	}
}

func TestBatches(t *testing.T) {
	o := uid.PoolOptions[uint8]{}
	p := uid.NewPool[uint8](o.WithRange(1, 4), o.WithStrategy(uid.Sequential))
	if p.ReserveN([]uint8{1, 1}) || p.ReserveN([]uint8{1, 5}) || p.Size() != 0 {
		t.Fatal("reserve atomicity")
	}
	if _, e := p.AcquireN(5); !errors.Is(e, uid.ErrPoolExhausted) || p.Size() != 0 {
		t.Fatal("acquire atomicity")
	}
	if _, e := p.AcquireN(-1); !errors.Is(e, uid.ErrInvalidCount) {
		t.Fatal(e)
	}
	if !p.ReserveN([]uint8{1, 4}) {
		t.Fatal("reserve batch")
	}
	ids, e := p.AcquireN(2)
	if e != nil || !reflect.DeepEqual(ids, []uint8{2, 3}) {
		t.Fatal(ids, e)
	}
	if p.ReleaseN([]uint8{1, 1}) || p.ReleaseN([]uint8{1, 5}) || p.Size() != 4 {
		t.Fatal("release atomicity")
	}
	if !p.ReleaseN([]uint8{1, 2, 3, 4}) || p.Available() != 4 {
		t.Fatal("release batch")
	}
}

func TestContext(t *testing.T) {
	o := uid.PoolOptions[uint8]{}
	p := uid.NewPool[uint8](o.WithRange(1, 1))
	if !p.Reserve(1) {
		t.Fatal("reserve")
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		id, e := p.AcquireContext(ctx)
		if e == nil && id != 1 {
			e = errors.New("wrong ID")
		}
		done <- e
	}()
	select {
	case e := <-done:
		t.Fatal("unexpected completion", e)
	case <-time.After(5 * time.Millisecond):
	}
	p.Release(1)
	if e := <-done; e != nil {
		t.Fatal(e)
	}
	cancelled, stop := context.WithCancel(context.Background())
	stop()
	if _, e := p.AcquireContext(cancelled); !errors.Is(e, context.Canceled) {
		t.Fatal(e)
	}
	timeout, end := context.WithTimeout(context.Background(), 5*time.Millisecond)
	defer end()
	if _, e := p.AcquireContext(timeout); !errors.Is(e, context.DeadlineExceeded) {
		t.Fatal(e)
	}
	p.Release(1)
	if _, e := p.AcquireContext(cancelled); !errors.Is(e, context.Canceled) || p.Size() != 0 {
		t.Fatal("cancelled context acquired ID", e)
	}
}

// Cross-check all policies against a simple model, including range boundaries.
func TestPoolModel(t *testing.T) {
	const low, high = uint64(math.MaxUint64 - 63), uint64(math.MaxUint64)
	o := uid.PoolOptions[uint64]{}
	for _, strategy := range []uid.AllocationStrategy{uid.Random, uid.Sequential, uid.RoundRobin} {
		for _, reuse := range []uid.ReusePolicy{uid.ReuseReleased, uid.RetireReleased} {
			p := uid.NewPool[uint64](o.WithRange(low, high), o.WithStrategy(strategy), o.WithReusePolicy(reuse))
			r := rand.New(rand.NewSource(42))
			var state [64]uint8
			cursor := 0
			for i := 0; i < 10000; i++ {
				ix := r.Intn(len(state))
				id := low + uint64(ix)
				switch r.Intn(3) {
				case 0:
					want := state[ix] == 0
					if p.Reserve(id) != want {
						t.Fatal("reserve mismatch", i)
					}
					if want {
						state[ix] = 1
					}
				case 1:
					want := state[ix] == 1
					if p.Release(id) != want {
						t.Fatal("release mismatch", i)
					}
					if want {
						if reuse == uid.RetireReleased {
							state[ix] = 2
						} else {
							state[ix] = 0
						}
					}
				case 2:
					n, e := p.Acquire()
					expected := -1
					for j := 0; j < len(state); j++ {
						k := j
						if strategy == uid.RoundRobin {
							k = (cursor + j) % len(state)
						}
						if state[k] == 0 {
							expected = k
							break
						}
					}
					if expected < 0 {
						if !errors.Is(e, uid.ErrPoolExhausted) {
							t.Fatal("exhaustion", e)
						}
					} else {
						if e != nil || n < low || n > high {
							t.Fatal("acquire", n, e)
						}
						k := int(n - low)
						if state[k] != 0 || (strategy != uid.Random && k != expected) {
							t.Fatal("selection mismatch", i, k, expected)
						}
						state[k] = 1
						if strategy == uid.RoundRobin {
							cursor = (k + 1) % len(state)
						}
					}
				}
				var counts [3]uint64
				for k, v := range state {
					counts[v]++
					if p.Contains(low+uint64(k)) != (v == 1) || p.IsRetired(low+uint64(k)) != (v == 2) {
						t.Fatal("membership", i, k, v)
					}
				}
				s := p.Snapshot()
				if s.Available != counts[0] || s.Allocated != counts[1] || s.Retired != counts[2] {
					t.Fatal("snapshot", s, counts)
				}
			}
		}
	}
}

func BenchmarkPoolAcquireRelease(b *testing.B) {
	p := uid.NewPool[uint64]()
	// Keep an active set so the benchmark represents long-lived allocators.
	if _, e := p.AcquireN(1024); e != nil {
		b.Fatal(e)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		l, e := p.AcquireLease()
		if e != nil || !p.ReleaseLease(l) {
			b.Fatal(e)
		}
	}
}
