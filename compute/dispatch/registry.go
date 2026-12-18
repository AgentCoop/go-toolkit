package dispatch

import (
	"cmp"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"sync"
	"sync/atomic"

	"go-toolkit/compute/device"
)

var (
	// ErrInvalidRegistry reports a nil registry.
	ErrInvalidRegistry = errors.New("compute/dispatch: invalid registry")
	// ErrFrozen reports an attempt to mutate a frozen registry.
	ErrFrozen = errors.New("compute/dispatch: registry frozen")
	// ErrNotFrozen reports resolution before a registry has been published.
	ErrNotFrozen = errors.New("compute/dispatch: registry not frozen")
	// ErrInvalidCandidate reports a malformed candidate or nil kernel.
	ErrInvalidCandidate = errors.New("compute/dispatch: invalid candidate")
	// ErrDuplicateCandidate reports a duplicate implementation ID in one bucket.
	ErrDuplicateCandidate = errors.New("compute/dispatch: duplicate candidate")
	// ErrUnsupportedKernel reports that no compatible kernel is registered.
	ErrUnsupportedKernel = errors.New("compute/dispatch: unsupported kernel")
)

// Candidate binds a typed kernel to a dispatch key. Driver restricts selection
// to one backend provider (empty means any provider of the key's kind, so only
// use it for genuinely portable kernels). Requires lists usable device
// capabilities. Higher Priority wins; ties use lexicographically smaller ID.
// Deterministic declares eligibility for a deterministic request. Supports may
// inspect full operand metadata, must be side-effect free, safe for concurrent
// calls, and must not mutate or retain the Request's slices.
type Candidate[F any] struct {
	ID            string
	Driver        string
	Requires      []device.Feature
	Priority      int
	Deterministic bool
	Supports      func(Request) bool
	// SupportsVector is an optional rank-one metadata predicate; non-vector requests are ineligible.
	SupportsVector func([]VectorOperand) bool
	Kernel         F
}

type candidateEntry struct {
	id             string
	driver         string
	requires       []device.Feature
	priority       int
	deterministic  bool
	supports       func(Request) bool
	supportsVector func([]VectorOperand) bool
	kernel         any
}

type operationEntry struct {
	id      *operationID
	buckets map[Key][]candidateEntry
}

// Registry supports concurrent registration before Freeze and lock-free
// concurrent resolution afterwards. The zero value is an empty mutable
// registry. Do not copy it after first use.
type Registry struct {
	mu     sync.Mutex
	frozen atomic.Bool
	ops    map[string]*operationEntry
}

// New returns an empty mutable registry.
func New() *Registry { return &Registry{} }

// IsFrozen reports whether registration has been permanently disabled.
func (r *Registry) IsFrozen() bool { return r != nil && r.frozen.Load() }

// Freeze orders all candidates and publishes an immutable registry. Repeated
// calls are safe; no user-supplied predicate or kernel is invoked here.
func (r *Registry) Freeze() error {
	if r == nil {
		return ErrInvalidRegistry
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.frozen.Load() {
		return nil
	}
	for _, op := range r.ops {
		for _, candidates := range op.buckets {
			slices.SortFunc(candidates, func(a, b candidateEntry) int {
				if c := cmp.Compare(b.priority, a.priority); c != 0 {
					return c
				}
				return cmp.Compare(a.id, b.id)
			})
		}
	}
	r.frozen.Store(true)
	return nil
}

// Register inserts a typed kernel before publication. Duplicate candidate IDs
// are rejected within the same operation/key bucket; distinct tokens with the
// same operation name are rejected even if their function types match.
// The feature slice is copied, but the callback/kernel code is trusted.
func Register[F any](r *Registry, op Operation[F], key Key, candidate Candidate[F]) error {
	if r == nil {
		return ErrInvalidRegistry
	}
	if r.IsFrozen() {
		return ErrFrozen
	}
	if op.id == nil {
		return ErrInvalidOperation
	}
	if err := key.Validate(); err != nil {
		return err
	}
	if !validIdentifier(candidate.ID) {
		return fmt.Errorf("%w: invalid ID %q", ErrInvalidCandidate, candidate.ID)
	}
	if candidate.Driver != "" {
		if err := (device.ID{Kind: key.Device, Driver: candidate.Driver}).Validate(); err != nil {
			return fmt.Errorf("%w: %w", ErrInvalidCandidate, err)
		}
	}
	for _, f := range candidate.Requires {
		if f == "" {
			return fmt.Errorf("%w: empty feature", ErrInvalidCandidate)
		}
	}
	fn := reflect.ValueOf(candidate.Kernel)
	if fn.Kind() != reflect.Func || fn.IsNil() {
		return fmt.Errorf("%w: %s has no nonnil function", ErrInvalidCandidate, candidate.ID)
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.frozen.Load() {
		return ErrFrozen
	}
	if r.ops == nil {
		r.ops = make(map[string]*operationEntry)
	}
	entry := r.ops[op.id.name]
	if entry == nil {
		entry = &operationEntry{id: op.id, buckets: make(map[Key][]candidateEntry)}
		r.ops[op.id.name] = entry
	} else if entry.id != op.id {
		return fmt.Errorf("%w: %s", ErrOperationConflict, op.id.name)
	}
	bucket := entry.buckets[key]
	for _, c := range bucket {
		if c.id == candidate.ID {
			return fmt.Errorf("%w: %s / %s", ErrDuplicateCandidate, op.id.name, candidate.ID)
		}
	}
	entry.buckets[key] = append(bucket, candidateEntry{
		id: candidate.ID, driver: candidate.Driver, requires: slices.Clone(candidate.Requires),
		priority: candidate.Priority, deterministic: candidate.Deterministic,
		supports: candidate.Supports, supportsVector: candidate.SupportsVector, kernel: candidate.Kernel,
	})
	return nil
}
