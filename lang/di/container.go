// Package di provides explicit, typed factory registration and dependency
// resolution with container-owned singleton and scope-owned lifetimes.
package di

import (
	"errors"
	"fmt"
	"reflect"
	"sync"

	"go-toolkit/lang/funcopt"
)

var (
	ErrNotRegistered       = errors.New("di: service not registered")
	ErrDuplicate           = errors.New("di: duplicate registration")
	ErrInvalidRegistration = errors.New("di: invalid registration")
	ErrSealed              = errors.New("di: registration is sealed")
	ErrClosed              = errors.New("di: closed")
	ErrBusy                = errors.New("di: operation in progress")
	ErrOpenScopes          = errors.New("di: open child scopes")
	ErrScopeRequired       = errors.New("di: scope required")
	ErrCaptiveDependency   = errors.New("di: singleton cannot capture a scoped service")
	ErrCycle               = errors.New("di: circular dependency")
	ErrFactoryPanic        = errors.New("di: factory panicked")
	ErrFactoryAborted      = errors.New("di: factory did not return")
	ErrResolverExpired     = errors.New("di: factory resolver expired")
	ErrTypeMismatch        = errors.New("di: resolved value has unexpected type")
	ErrInvalidScope        = errors.New("di: invalid scope configuration")
	ErrCleanupPanic        = errors.New("di: cleanup panicked")
)

// Key identifies a service by its declared type and optional name.
type Key struct {
	Type       reflect.Type
	Identifier string
}

// KeyFor returns the exact declared type, including interface types.
func KeyFor[T any](identifier string) Key {
	return Key{Type: reflect.TypeFor[T](), Identifier: identifier}
}

func (k Key) String() string {
	if k.Identifier == "" {
		return fmt.Sprint(k.Type)
	}
	return fmt.Sprintf("%v[%q]", k.Type, k.Identifier)
}

// Lifecycle specifies the ownership and caching policy of a provider.
type Lifecycle uint8

const (
	Singleton Lifecycle = iota
	Scoped
	Transient
)

// Resolver is the resolution capability consumed by factories and callers.
// A factory must use the supplied resolver synchronously and must not retain
// it or bypass it with a new top-level resolution.
type Resolver interface {
	Resolve(Key) (any, error)
}

// Factory constructs a service using the current resolution operation.
type Factory[T any] func(Resolver) (T, error)

// ContainerOptions configures a container before use.
type ContainerOptions struct{ allowOverride bool }

// WithAllowOverride permits replacement before the first resolution.
func (ContainerOptions) WithAllowOverride() funcopt.Option[ContainerOptions] {
	return func(o *ContainerOptions) { o.allowOverride = true }
}

// RegisterOptions configures a provider.
type RegisterOptions struct {
	lifecycle  Lifecycle
	identifier string
}

// WithLifecycle selects the provider's ownership policy (default Singleton).
func (RegisterOptions) WithLifecycle(l Lifecycle) funcopt.Option[RegisterOptions] {
	return func(o *RegisterOptions) { o.lifecycle = l }
}

// WithIdentifier registers an independently named implementation.
func (RegisterOptions) WithIdentifier(id string) funcopt.Option[RegisterOptions] {
	return func(o *RegisterOptions) { o.identifier = id }
}

type provider struct {
	key       Key
	lifecycle Lifecycle
	factory   func(Resolver) (any, error)
	cleanup   func(any) error
}

type cleanupAction struct {
	key Key
	run func() error
}

type instanceEntry struct {
	key   Key
	ready chan struct{}
	done  bool // protected by Container.mu
	value any
	err   error
}

// Container owns registrations, singleton instances and resolution
// coordination. Use New or the zero value; do not copy after first use.
// Registrations are frozen on the first resolution attempt.
type Container struct {
	mu        sync.Mutex
	opts      ContainerOptions
	providers map[Key]*provider
	instances map[*provider]*instanceEntry
	waits     map[*instanceEntry]map[*instanceEntry]int
	cleanups  []cleanupAction
	sealed    bool
	active    int
	scopes    int
	closing   bool
	closed    bool
	closeErr  error
}

// New constructs an independent dependency container.
func New(opts ...funcopt.Option[ContainerOptions]) *Container {
	c := &Container{}
	funcopt.Apply(&c.opts, opts...)
	return c
}

// Register installs a typed factory. Successful registration does not run it.
func Register[T any](c *Container, f Factory[T], opts ...funcopt.Option[RegisterOptions]) error {
	return RegisterWithCleanup(c, f, nil, opts...)
}

// RegisterWithCleanup installs a factory and optional typed cleanup callback.
// Cleanup runs only for successfully created cached instances, in reverse
// completion order. Transient instances are caller-owned, so registering
// cleanup for a transient provider is rejected. No implicit io.Closer calls.
func RegisterWithCleanup[T any](c *Container, f Factory[T], cleanup func(T) error, opts ...funcopt.Option[RegisterOptions]) error {
	if c == nil || f == nil {
		return ErrInvalidRegistration
	}
	var config RegisterOptions
	funcopt.Apply(&config, opts...)
	if config.lifecycle > Transient || (cleanup != nil && config.lifecycle == Transient) {
		return ErrInvalidRegistration
	}
	p := &provider{key: KeyFor[T](config.identifier), lifecycle: config.lifecycle,
		factory: func(r Resolver) (any, error) { return f(r) }}
	if cleanup != nil {
		p.cleanup = func(v any) error {
			typed, err := asType[T](v)
			if err != nil {
				return err
			}
			return cleanup(typed)
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closing || c.closed {
		return ErrClosed
	}
	if c.sealed {
		return ErrSealed
	}
	if c.providers[p.key] != nil && !c.opts.allowOverride {
		return fmt.Errorf("%w: %s", ErrDuplicate, p.key)
	}
	if c.providers == nil {
		c.providers = make(map[Key]*provider)
	}
	c.providers[p.key] = p
	return nil
}

// Resolve resolves a service of the exact requested type.
func Resolve[T any](r Resolver) (T, error) { return ResolveNamed[T](r, "") }

// ResolveNamed resolves a service registered under an identifier.
func ResolveNamed[T any](r Resolver, identifier string) (T, error) {
	var zero T
	if r == nil {
		return zero, ErrInvalidRegistration
	}
	v, err := r.Resolve(KeyFor[T](identifier))
	if err != nil {
		return zero, err
	}
	return asType[T](v)
}

func asType[T any](v any) (T, error) {
	var zero T
	if v == nil {
		switch reflect.TypeFor[T]().Kind() {
		case reflect.Interface, reflect.Pointer, reflect.Map, reflect.Slice, reflect.Func, reflect.Chan, reflect.UnsafePointer:
			return zero, nil
		}
	}
	if typed, ok := v.(T); ok {
		return typed, nil
	}
	return zero, fmt.Errorf("%w: want %v, got %T", ErrTypeMismatch, reflect.TypeFor[T](), v)
}

// Resolve starts a new top-level resolution without a scope.
func (c *Container) Resolve(key Key) (any, error) { return c.resolveRoot(nil, key) }

func (c *Container) beginLocked(s *Scope) error {
	if c.closed || c.closing || (s != nil && (s.closed || s.closing)) {
		return ErrClosed
	}
	c.sealed = true
	c.active++
	if s != nil {
		s.active++
	}
	return nil
}

func (c *Container) end(s *Scope) {
	c.mu.Lock()
	c.active--
	if s != nil {
		s.active--
	}
	c.mu.Unlock()
}

// Close disposes singleton instances after all scopes have been closed.
// It returns ErrBusy during active resolution or another Close, and
// ErrOpenScopes while scopes remain open. Subsequent completed closes
// return the same cleanup result. No user callback runs under the mutex.
func (c *Container) Close() error {
	c.mu.Lock()
	if c.closed {
		err := c.closeErr
		c.mu.Unlock()
		return err
	}
	if c.closing || c.active > 0 {
		c.mu.Unlock()
		return ErrBusy
	}
	if c.scopes > 0 {
		c.mu.Unlock()
		return ErrOpenScopes
	}
	c.closing = true
	actions := c.cleanups
	c.cleanups = nil
	c.instances = nil
	c.providers = nil
	c.mu.Unlock()
	err := runCleanups(actions)
	c.mu.Lock()
	c.closeErr = err
	c.closed = true
	c.closing = false
	c.mu.Unlock()
	return err
}

func runCleanups(actions []cleanupAction) error {
	var errs []error
	for i := len(actions) - 1; i >= 0; i-- {
		a := actions[i]
		if err := runCleanup(a.run); err != nil {
			errs = append(errs, fmt.Errorf("cleanup %s: %w", a.key, err))
		}
	}
	return errors.Join(errs...)
}

func runCleanup(fn func() error) (err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("%w: %v", ErrCleanupPanic, p)
		}
	}()
	return fn()
}
