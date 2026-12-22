package uid

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"sort"
	"sync"

	"go-toolkit/lang/funcopt"
)

var (
	ErrPoolExhausted       = errors.New("uid: ID pool exhausted")
	ErrIDUnavailable       = errors.New("uid: ID unavailable")
	ErrInvalidCount        = errors.New("uid: invalid allocation count")
	ErrInvalidPolicy       = errors.New("uid: invalid allocation policy")
	ErrGenerationExhausted = errors.New("uid: lease generation exhausted")
)

// Pool preserves the minimal interface of the original UID pool.
type Pool[T PoolType] interface {
	Acquire() (T, error)
	Release(T) bool
	Reserve(T) bool
	Contains(T) bool
	Size() int
	Capacity() uint64
}

// AllocationStrategy selects an available identifier.
type AllocationStrategy uint8

const (
	Random     AllocationStrategy = iota // Uniform random selection; not cryptographic.
	Sequential                           // Lowest available ID.
	RoundRobin                           // First available ID at or after the allocation cursor, wrapping as needed.
)

// ReusePolicy determines whether released identifiers can be allocated again.
type ReusePolicy uint8

const (
	ReuseReleased  ReusePolicy = iota
	RetireReleased             // Permanently removes released IDs from this pool.
)

// PoolOptions configures the ID range, ordering and reuse policy.
type PoolOptions[T PoolType] struct {
	min, max T
	strategy AllocationStrategy
	reuse    ReusePolicy
}

func (PoolOptions[T]) WithRange(min, max T) funcopt.Option[PoolOptions[T]] {
	return func(o *PoolOptions[T]) { o.min, o.max = min, max }
}
func (PoolOptions[T]) WithStrategy(s AllocationStrategy) funcopt.Option[PoolOptions[T]] {
	return func(o *PoolOptions[T]) { o.strategy = s }
}
func (PoolOptions[T]) WithReusePolicy(r ReusePolicy) funcopt.Option[PoolOptions[T]] {
	return func(o *PoolOptions[T]) { o.reuse = r }
}

// Lease identifies a specific allocation, protecting against stale releases
// after numeric IDs are reused. It is valid only for the originating pool.
// Leases are local lifetime tokens, not authorization credentials.
type Lease[T PoolType] struct {
	ID         T
	Generation uint64
	owner      *Allocator[T]
}

// PoolSnapshot is an internally consistent view of pool state.
type PoolSnapshot[T PoolType] struct {
	Min, Max                                T
	Capacity, Available, Allocated, Retired uint64
	Strategy                                AllocationStrategy
	ReusePolicy                             ReusePolicy
}

// Allocator is a concurrency-safe sparse pool. Do not copy after construction.
// Operations take expected logarithmic time in the number of free intervals,
// and storage is independent of the size of the configured ID space.
type Allocator[T PoolType] struct {
	mu                          sync.RWMutex
	min, max                    T
	capacity                    uint64
	strategy                    AllocationStrategy
	reuse                       ReusePolicy
	free                        *interval
	active                      map[T]uint64
	retired, generation, cursor uint64
	changed                     chan struct{}
}

// NewPool creates an empty pool and panics on invalid options. By default all
// nonzero values are available, selected randomly and reusable on release.
func NewPool[T PoolType](opts ...funcopt.Option[PoolOptions[T]]) *Allocator[T] {
	p, err := NewPoolChecked[T](opts...)
	if err != nil {
		panic(err)
	}
	return p
}

// NewPoolChecked is the error-returning constructor.
func NewPoolChecked[T PoolType](opts ...funcopt.Option[PoolOptions[T]]) (*Allocator[T], error) {
	config := PoolOptions[T]{min: 1, max: ^T(0)}
	funcopt.Apply(&config, opts...)
	if config.min == 0 || config.min > config.max {
		return nil, ErrInvalidRange
	}
	if config.strategy > RoundRobin || config.reuse > RetireReleased {
		return nil, ErrInvalidPolicy
	}
	capacity := uint64(config.max) - uint64(config.min) + 1
	return &Allocator[T]{min: config.min, max: config.max, capacity: capacity,
		strategy: config.strategy, reuse: config.reuse, free: newInterval(0, capacity-1),
		active: make(map[T]uint64)}, nil
}

func (p *Allocator[T]) offset(id T) (uint64, bool) {
	if id < p.min || id > p.max {
		return 0, false
	}
	return uint64(id) - uint64(p.min), true
}

// allocate and choose require the write lock and sufficient availability.
func (p *Allocator[T]) allocate(offset uint64) Lease[T] {
	p.free = take(p.free, offset)
	p.generation++
	id := T(uint64(p.min) + offset)
	p.active[id] = p.generation
	return Lease[T]{ID: id, Generation: p.generation, owner: p}
}

func (p *Allocator[T]) choose() uint64 {
	switch p.strategy {
	case Sequential:
		return byRank(p.free, 0)
	case RoundRobin:
		offset, ok := atOrAfter(p.free, p.cursor)
		if !ok {
			offset = byRank(p.free, 0)
		}
		p.cursor = (offset + 1) % p.capacity
		return offset
	default:
		return byRank(p.free, rand.Uint64N(cardinality(p.free)))
	}
}

func (p *Allocator[T]) canAcquire(n uint64) error {
	if n > math.MaxUint64-p.generation {
		return ErrGenerationExhausted
	}
	if n > cardinality(p.free) {
		return ErrPoolExhausted
	}
	return nil
}

// Acquire reserves one available ID.
func (p *Allocator[T]) Acquire() (T, error) {
	l, err := p.AcquireLease()
	return l.ID, err
}

// AcquireLease reserves one ID and returns its allocation lifetime token.
func (p *Allocator[T]) AcquireLease() (Lease[T], error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if err := p.canAcquire(1); err != nil {
		return Lease[T]{}, err
	}
	return p.allocate(p.choose()), nil
}

// AcquireContext waits for a reusable ID or context cancellation.
// It makes no FIFO fairness guarantee. Permanent exhaustion returns immediately.
func (p *Allocator[T]) AcquireContext(ctx context.Context) (T, error) {
	l, err := p.AcquireLeaseContext(ctx)
	return l.ID, err
}

// AcquireLeaseContext is the cancellable form of AcquireLease.
func (p *Allocator[T]) AcquireLeaseContext(ctx context.Context) (Lease[T], error) {
	for {
		p.mu.Lock()
		if err := ctx.Err(); err != nil {
			p.mu.Unlock()
			return Lease[T]{}, err
		}
		err := p.canAcquire(1)
		if err == nil {
			l := p.allocate(p.choose())
			p.mu.Unlock()
			return l, nil
		}
		if err != ErrPoolExhausted || p.reuse == RetireReleased {
			p.mu.Unlock()
			return Lease[T]{}, err
		}
		if p.changed == nil {
			p.changed = make(chan struct{})
		}
		ch := p.changed
		p.mu.Unlock()
		select {
		case <-ctx.Done():
			return Lease[T]{}, ctx.Err()
		case <-ch:
		}
	}
}

// AcquireN reserves n IDs atomically, or changes nothing on exhaustion.
func (p *Allocator[T]) AcquireN(n int) ([]T, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if n < 0 {
		return nil, ErrInvalidCount
	}
	if err := p.canAcquire(uint64(n)); err != nil {
		return nil, err
	}
	ids := make([]T, n)
	for i := range ids {
		ids[i] = p.allocate(p.choose()).ID
	}
	return ids, nil
}

// Reserve reserves a particular ID, returning false if unavailable.
func (p *Allocator[T]) Reserve(id T) bool {
	_, err := p.ReserveLease(id)
	return err == nil
}

// ReserveLease reserves a particular ID and returns its current allocation token.
func (p *Allocator[T]) ReserveLease(id T) (Lease[T], error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	off, ok := p.offset(id)
	if !ok || containing(p.free, off) == nil {
		return Lease[T]{}, ErrIDUnavailable
	}
	if err := p.canAcquire(1); err != nil {
		return Lease[T]{}, err
	}
	return p.allocate(off), nil
}

// ReserveN atomically reserves all requested IDs. Invalid or repeated IDs
// are rejected without changing the pool or the generation counter.
func (p *Allocator[T]) ReserveN(ids []T) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.canAcquire(uint64(len(ids))) != nil {
		return false
	}
	seen := make(map[T]struct{}, len(ids))
	for _, id := range ids {
		off, ok := p.offset(id)
		if _, dup := seen[id]; dup || !ok || containing(p.free, off) == nil {
			return false
		}
		seen[id] = struct{}{}
	}
	for _, id := range ids {
		off, _ := p.offset(id)
		p.allocate(off)
	}
	return true
}

func (p *Allocator[T]) release(id T) {
	delete(p.active, id)
	if p.reuse == RetireReleased {
		p.retired++
	} else {
		off, _ := p.offset(id)
		p.free = put(p.free, off)
	}
	if len(p.active) == 0 {
		p.active = make(map[T]uint64)
	}
}

func (p *Allocator[T]) notifyRelease() {
	if p.changed != nil {
		close(p.changed)
		p.changed = nil
	}
}

// Release releases the current allocation of id. Use ReleaseLease whenever
// a late release could accidentally release a subsequent allocation.
func (p *Allocator[T]) Release(id T) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if _, ok := p.active[id]; !ok {
		return false
	}
	p.release(id)
	p.notifyRelease()
	return true
}

// ReleaseLease releases only the exact allocation indicated by the lease.
func (p *Allocator[T]) ReleaseLease(l Lease[T]) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if l.owner != p || l.Generation == 0 || p.active[l.ID] != l.Generation {
		return false
	}
	p.release(l.ID)
	p.notifyRelease()
	return true
}

// ReleaseN releases all IDs atomically, rejecting duplicates or unknown IDs.
func (p *Allocator[T]) ReleaseN(ids []T) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	seen := make(map[T]struct{}, len(ids))
	for _, id := range ids {
		_, active := p.active[id]
		if _, dup := seen[id]; dup || !active {
			return false
		}
		seen[id] = struct{}{}
	}
	for _, id := range ids {
		p.release(id)
	}
	if len(ids) > 0 {
		p.notifyRelease()
	}
	return true
}

// Contains reports whether id is currently allocated.
func (p *Allocator[T]) Contains(id T) bool {
	p.mu.RLock()
	defer p.mu.RUnlock()
	_, ok := p.active[id]
	return ok
}

// ContainsLease reports whether an exact allocation is still active.
func (p *Allocator[T]) ContainsLease(l Lease[T]) bool {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return l.owner == p && l.Generation != 0 && p.active[l.ID] == l.Generation
}

// IsRetired reports whether an ID has been permanently released.
func (p *Allocator[T]) IsRetired(id T) bool {
	p.mu.RLock()
	defer p.mu.RUnlock()
	off, ok := p.offset(id)
	return ok && p.reuse == RetireReleased && p.active[id] == 0 && containing(p.free, off) == nil
}

// Size returns the number of currently allocated IDs.
func (p *Allocator[T]) Size() int {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return len(p.active)
}

// Capacity is the original capacity, including permanently retired IDs.
func (p *Allocator[T]) Capacity() uint64 { return p.capacity }

// Available returns the current number of free identifiers.
func (p *Allocator[T]) Available() uint64 {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return cardinality(p.free)
}

// Snapshot captures pool size, availability, retirement and configuration.
func (p *Allocator[T]) Snapshot() PoolSnapshot[T] {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return PoolSnapshot[T]{Min: p.min, Max: p.max, Capacity: p.capacity,
		Available: cardinality(p.free), Allocated: uint64(len(p.active)), Retired: p.retired,
		Strategy: p.strategy, ReusePolicy: p.reuse}
}

// AllocatedIDs returns a sorted, detached snapshot of allocated IDs.
func (p *Allocator[T]) AllocatedIDs() []T {
	p.mu.RLock()
	ids := make([]T, 0, len(p.active))
	for id := range p.active {
		ids = append(ids, id)
	}
	p.mu.RUnlock()
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	return ids
}
