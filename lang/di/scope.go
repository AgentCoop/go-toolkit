package di

import (
	"context"

	"go-toolkit/lang/funcopt"
)

// ScopeOptions configures child scope ownership.
type ScopeOptions struct{ inherit bool }

// WithInheritedInstances makes a child share its parent's effective scoped
// cache from the outset. It does not depend on which scope resolves first.
func (ScopeOptions) WithInheritedInstances() funcopt.Option[ScopeOptions] {
	return func(o *ScopeOptions) { o.inherit = true }
}

// Scope owns cached scoped instances. Children are isolated by default.
// A scope must be created by a container or parent scope and not copied.
type Scope struct {
	container *Container
	parent    *Scope
	owner     *Scope
	instances map[*provider]*instanceEntry
	cleanups  []cleanupAction
	children  int
	active    int
	closing   bool
	closed    bool
	closeErr  error
}

// NewScope creates an independent scope. A root scope cannot inherit.
func (c *Container) NewScope(opts ...funcopt.Option[ScopeOptions]) (*Scope, error) {
	return c.newScope(nil, opts)
}

// NewChildScope creates a child with its own cache, unless configured to
// share the parent's effective cache.
func (s *Scope) NewChildScope(opts ...funcopt.Option[ScopeOptions]) (*Scope, error) {
	if s == nil || s.container == nil {
		return nil, ErrInvalidScope
	}
	return s.container.newScope(s, opts)
}

func (c *Container) newScope(parent *Scope, opts []funcopt.Option[ScopeOptions]) (*Scope, error) {
	var config ScopeOptions
	funcopt.Apply(&config, opts...)
	if parent == nil && config.inherit {
		return nil, ErrInvalidScope
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.closing || (parent != nil && (parent.closed || parent.closing)) {
		return nil, ErrClosed
	}
	s := &Scope{container: c, parent: parent}
	s.owner = s
	if parent != nil {
		parent.children++
		if config.inherit {
			s.owner = parent.owner
		}
	}
	c.scopes++
	return s, nil
}

// Resolve starts a new top-level resolution in this scope.
func (s *Scope) Resolve(key Key) (any, error) {
	if s == nil || s.container == nil {
		return nil, ErrInvalidScope
	}
	return s.container.resolveRoot(s, key)
}

// Close disposes instances owned by this scope. It refuses to close while
// resolutions or child scopes remain active. Shared inherited instances are
// disposed by their owning scope, not by the child.
func (s *Scope) Close() error {
	if s == nil || s.container == nil {
		return ErrInvalidScope
	}
	c := s.container
	c.mu.Lock()
	if s.closed {
		err := s.closeErr
		c.mu.Unlock()
		return err
	}
	if s.closing || s.active > 0 {
		c.mu.Unlock()
		return ErrBusy
	}
	if s.children > 0 {
		c.mu.Unlock()
		return ErrOpenScopes
	}
	s.closing = true
	actions := s.cleanups
	s.cleanups = nil
	s.instances = nil
	c.mu.Unlock()
	err := runCleanups(actions)
	c.mu.Lock()
	s.closed = true
	s.closing = false
	s.closeErr = err
	c.scopes--
	if s.parent != nil {
		s.parent.children--
	}
	c.mu.Unlock()
	return err
}

type contextKey struct{}

// ContextWithScope carries a scope explicitly; it does not own its lifetime.
func ContextWithScope(ctx context.Context, s *Scope) context.Context {
	return context.WithValue(ctx, contextKey{}, s)
}

// ScopeFromContext returns the attached scope, if any.
func ScopeFromContext(ctx context.Context) *Scope {
	s, _ := ctx.Value(contextKey{}).(*Scope)
	return s
}
