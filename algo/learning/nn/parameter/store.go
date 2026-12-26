// Package parameter owns named trainable values in one contiguous resident
// allocation. Parameter handles borrow shape/offset metadata from a Store.
package parameter

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"slices"
	"strings"

	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/nn/initialization"
	"go-toolkit/compute"
	"go-toolkit/compute/view"
)

// Spec describes the shape and initialization of a named parameter.
type Spec struct {
	Name       string
	Rows, Cols int
	Init       initialization.Initializer
}

// Info is detached layout metadata. Offset indexes the flattened values.
type Info struct {
	Name               string
	Rows, Cols, Offset int
}

func (i Info) Len() int { return i.Rows * i.Cols }

// Store owns all trainable values on one explicit compute execution.
// It is not concurrency-safe, and must not be copied.
type Store struct {
	w        *resident.Workspace
	values   view.Vector[float64]
	layout   []Info
	closed   bool
	revision uint64
	closeErr error
}

// New validates names, dimensions and initializer results before uploading
// a single allocation. A zero-length spec list represents a parameterless
// model. Initializers share a local RNG seeded by seed.
func New(ctx context.Context, e *compute.Execution, specs []Spec, seed int64) (*Store, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	layout := make([]Info, len(specs))
	names := make(map[string]bool, len(specs))
	n := 0
	for i, s := range specs {
		if strings.TrimSpace(s.Name) == "" || names[s.Name] {
			return nil, learning.ErrInvalidOption
		}
		if s.Rows < 1 || s.Cols < 1 || s.Rows > math.MaxInt/s.Cols || s.Rows*s.Cols > math.MaxInt/8-n {
			return nil, learning.ErrDimension
		}
		names[s.Name] = true
		layout[i] = Info{s.Name, s.Rows, s.Cols, n}
		n += s.Rows * s.Cols
	}
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	store := &Store{w: w, layout: layout}
	if n == 0 {
		return store, nil
	}
	data := make([]float64, n)
	rng := rand.New(rand.NewSource(seed))
	for i, s := range specs {
		if err := ctx.Err(); err != nil {
			return nil, errors.Join(err, store.Close())
		}
		off := layout[i].Offset
		if err := initialization.Fill(s.Init, rng, s.Rows, s.Cols, data[off:off+s.Rows*s.Cols]); err != nil {
			return nil, errors.Join(err, store.Close())
		}
	}
	store.values, err = resident.Upload(ctx, w, data)
	if err != nil {
		return nil, errors.Join(err, store.Close())
	}
	return store, nil
}
func (s *Store) Execution() *compute.Execution {
	if s == nil || s.closed || s.w == nil {
		return nil
	}
	return s.w.Exec
}
func (s *Store) Layout() []Info {
	if s == nil || s.closed {
		return nil
	}
	return slices.Clone(s.layout)
}
func (s *Store) Len() int {
	if s == nil || s.closed {
		return 0
	}
	return s.values.Len()
}
func (s *Store) Count() int {
	if s == nil || s.closed {
		return 0
	}
	return len(s.layout)
}
func (s *Store) Close() error {
	if s == nil {
		return nil
	}
	if s.closed {
		return s.closeErr
	}
	s.closed = true
	if s.w != nil {
		s.closeErr = s.w.Close()
	}
	s.values = view.Vector[float64]{}
	s.layout = nil
	return s.closeErr
}
func (s *Store) check() error {
	if s == nil || s.closed || s.w == nil {
		return compute.ErrClosed
	}
	return s.w.Exec.Device().Validate()
}

// Revision changes whenever a parameter write is announced. It allows
// dependent caches to reject data computed with earlier parameter values.
func (s *Store) Revision() uint64 {
	if s == nil {
		return 0
	}
	return s.revision
}

// MarkUpdated invalidates dependent caches. Call before modifying any
// borrowed parameter view, including writes that may fail partially.
func (s *Store) MarkUpdated() {
	if s != nil && !s.closed {
		s.revision++
	}
}

// Flat returns the borrowed mutable parameter vector for use by a resident
// optimizer. The caller must order all accesses, call MarkUpdated before
// writes, and keep Store alive.
func (s *Store) Flat() (view.Vector[float64], error) {
	if err := s.check(); err != nil {
		return view.Vector[float64]{}, err
	}
	if s.Len() == 0 {
		return view.Vector[float64]{}, learning.ErrDimension
	}
	return s.values, nil
}

// View returns the borrowed parameter view for layout entry index.
func (s *Store) View(index int) (view.Vector[float64], error) {
	if err := s.check(); err != nil {
		return view.Vector[float64]{}, err
	}
	if index < 0 || index >= len(s.layout) {
		return view.Vector[float64]{}, learning.ErrDimension
	}
	i := s.layout[index]
	return s.values.Slice(i.Offset, i.Offset+i.Len())
}

// Values explicitly reads a detached snapshot of all parameters.
func (s *Store) Values(ctx context.Context) ([]float64, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := s.check(); err != nil {
		return nil, err
	}
	if s.Len() == 0 {
		return []float64{}, nil
	}
	return resident.Download(ctx, s.w, s.values)
}

// Load replaces the flattened parameter values, validating every value
// before writing. A backend write error may leave the allocation modified.
func (s *Store) Load(ctx context.Context, values []float64) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if err := s.check(); err != nil {
		return err
	}
	if len(values) != s.Len() {
		return learning.ErrDimension
	}
	if err := check.Values(values); err != nil {
		return err
	}
	if s.Len() == 0 {
		return nil
	}
	s.MarkUpdated()
	return resident.Write(ctx, s.w, s.values, values)
}
