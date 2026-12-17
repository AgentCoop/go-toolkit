package di_test

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"go-toolkit/lang/di"
)

type service struct{ id int32 }
type serviceA struct{}
type serviceB struct{}
type serviceC struct{}

func mustRegister[T any](t *testing.T, c *di.Container, f di.Factory[T], l di.Lifecycle) {
	t.Helper()
	if err := di.Register(c, f, di.RegisterOptions{}.WithLifecycle(l)); err != nil {
		t.Fatal(err)
	}
}
func mustResolve[T any](t *testing.T, r di.Resolver) T {
	t.Helper()
	v, err := di.Resolve[T](r)
	if err != nil {
		t.Fatal(err)
	}
	return v
}
func mustScope(t *testing.T, c *di.Container) *di.Scope {
	t.Helper()
	s, err := c.NewScope()
	if err != nil {
		t.Fatal(err)
	}
	return s
}
func mustClose(t *testing.T, c interface{ Close() error }) {
	t.Helper()
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
}
func checkError(t *testing.T, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("got %v, want %v", err, want)
	}
}

func TestIndependentContainersAndLifetimes(t *testing.T) {
	for _, l := range []di.Lifecycle{di.Singleton, di.Scoped, di.Transient} {
		t.Run(fmt.Sprint(l), func(t *testing.T) {
			c, d := di.New(), di.New()
			var calls atomic.Int32
			factory := func(di.Resolver) (*service, error) { return &service{id: calls.Add(1)}, nil }
			mustRegister(t, c, factory, l)
			mustRegister(t, d, factory, l)
			a, b, e := mustScope(t, c), mustScope(t, c), mustScope(t, d)
			x, y, z, q := mustResolve[*service](t, a), mustResolve[*service](t, a), mustResolve[*service](t, b), mustResolve[*service](t, e)
			if (x == y) != (l != di.Transient) || (x == z) != (l == di.Singleton) || x == q {
				t.Fatalf("incorrect lifetime %d", l)
			}
			if l == di.Scoped {
				_, err := di.Resolve[*service](c)
				checkError(t, err, di.ErrScopeRequired)
			}
			mustClose(t, a)
			mustClose(t, b)
			mustClose(t, e)
			mustClose(t, c)
			mustClose(t, d)
		})
	}
}

type named interface{ Name() string }
type name string

func (n name) Name() string { return string(n) }

func TestNamedAndInterfaceFactories(t *testing.T) {
	var c di.Container
	for _, id := range []string{"", "first", "second"} {
		id := id
		if err := di.Register[named](&c, func(di.Resolver) (named, error) { return name(id), nil }, di.RegisterOptions{}.WithIdentifier(id)); err != nil {
			t.Fatal(err)
		}
	}
	if di.KeyFor[named]("").Type != reflect.TypeFor[named]() {
		t.Fatal("wrong interface key")
	}
	if mustResolve[named](t, &c).Name() != "" {
		t.Fatal("default registration")
	}
	v, err := di.ResolveNamed[named](&c, "second")
	if err != nil || v.Name() != "second" {
		t.Fatal(v, err)
	}
	_, err = di.ResolveNamed[named](&c, "missing")
	checkError(t, err, di.ErrNotRegistered)
	mustClose(t, &c)
}

func TestRegistrationPolicy(t *testing.T) {
	c := di.New()
	f := func(di.Resolver) (int, error) { return 1, nil }
	checkError(t, di.Register[int](c, nil), di.ErrInvalidRegistration)
	checkError(t, di.Register(c, f, di.RegisterOptions{}.WithLifecycle(di.Lifecycle(255))), di.ErrInvalidRegistration)
	checkError(t, di.RegisterWithCleanup(c, f, func(int) error { return nil }, di.RegisterOptions{}.WithLifecycle(di.Transient)), di.ErrInvalidRegistration)
	if err := di.Register(c, f); err != nil {
		t.Fatal(err)
	}
	checkError(t, di.Register(c, f), di.ErrDuplicate)
	if mustResolve[int](t, c) != 1 {
		t.Fatal("incorrect value")
	}
	checkError(t, di.Register(c, func(di.Resolver) (string, error) { return "", nil }), di.ErrSealed)
	mustClose(t, c)
	checkError(t, di.Register(c, f), di.ErrClosed)
	_, err := di.Resolve[int](c)
	checkError(t, err, di.ErrClosed)

	d := di.New(di.ContainerOptions{}.WithAllowOverride())
	if err := di.Register(d, f); err != nil {
		t.Fatal(err)
	}
	if err := di.Register(d, func(di.Resolver) (int, error) { return 2, nil }); err != nil {
		t.Fatal(err)
	}
	if mustResolve[int](t, d) != 2 {
		t.Fatal("override did not replace factory")
	}
	checkError(t, di.Register(d, f), di.ErrSealed)
	mustClose(t, d)
}

func TestChildScopes(t *testing.T) {
	for _, inherit := range []bool{false, true} {
		for _, childFirst := range []bool{false, true} {
			c := di.New()
			var calls atomic.Int32
			mustRegister(t, c, func(di.Resolver) (*service, error) { return &service{id: calls.Add(1)}, nil }, di.Scoped)
			p := mustScope(t, c)
			ch, err := p.NewChildScope()
			if inherit {
				if err != nil {
					t.Fatal(err)
				}
				mustClose(t, ch)
				ch, err = p.NewChildScope(di.ScopeOptions{}.WithInheritedInstances())
			}
			if err != nil {
				t.Fatal(err)
			}
			var a, b *service
			if childFirst {
				b = mustResolve[*service](t, ch)
				a = mustResolve[*service](t, p)
			} else {
				a = mustResolve[*service](t, p)
				b = mustResolve[*service](t, ch)
			}
			if (a == b) != inherit {
				t.Fatalf("inherit=%t, childFirst=%t", inherit, childFirst)
			}
			checkError(t, p.Close(), di.ErrOpenScopes)
			checkError(t, c.Close(), di.ErrOpenScopes)
			ctx := di.ContextWithScope(context.Background(), ch)
			if di.ScopeFromContext(ctx) != ch || di.ScopeFromContext(context.Background()) != nil {
				t.Fatal("scope context")
			}
			mustClose(t, ch)
			mustClose(t, p)
			mustClose(t, c)
		}
	}
}

func TestConcurrentCachedInitialization(t *testing.T) {
	for _, l := range []di.Lifecycle{di.Singleton, di.Scoped} {
		c := di.New()
		var count atomic.Int32
		started := make(chan struct{})
		release := make(chan struct{})
		mustRegister(t, c, func(di.Resolver) (*service, error) {
			n := count.Add(1)
			if n == 1 {
				close(started)
			}
			<-release
			return &service{id: n}, nil
		}, l)
		s := mustScope(t, c)
		const n = 32
		var wg sync.WaitGroup
		out := make(chan *service, n)
		errs := make(chan error, n)
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func() { defer wg.Done(); v, err := di.Resolve[*service](s); out <- v; errs <- err }()
		}
		<-started
		checkError(t, s.Close(), di.ErrBusy)
		checkError(t, c.Close(), di.ErrBusy)
		close(release)
		wg.Wait()
		close(out)
		close(errs)
		for err := range errs {
			if err != nil {
				t.Fatal(err)
			}
		}
		first := <-out
		for x := range out {
			if x != first {
				t.Fatal("duplicate cached instance")
			}
		}
		if count.Load() != 1 {
			t.Fatalf("factory called %d times", count.Load())
		}
		mustClose(t, s)
		mustClose(t, c)
	}
}

func TestConcurrentIndependentFactories(t *testing.T) {
	c := di.New()
	arrived := make(chan struct{}, 2)
	release := make(chan struct{})
	mustRegister(t, c, func(di.Resolver) (serviceA, error) { arrived <- struct{}{}; <-release; return serviceA{}, nil }, di.Singleton)
	mustRegister(t, c, func(di.Resolver) (serviceB, error) { arrived <- struct{}{}; <-release; return serviceB{}, nil }, di.Singleton)
	done := make(chan error, 2)
	go func() { _, err := di.Resolve[serviceA](c); done <- err }()
	go func() { _, err := di.Resolve[serviceB](c); done <- err }()
	for i := 0; i < 2; i++ {
		select {
		case <-arrived:
		case <-time.After(2 * time.Second):
			close(release)
			t.Fatal("factories serialized")
		}
	}
	close(release)
	for i := 0; i < 2; i++ {
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	mustClose(t, c)
}

func TestNestedAndConcurrentCycles(t *testing.T) {
	for _, l := range []di.Lifecycle{di.Singleton, di.Scoped, di.Transient} {
		c := di.New()
		mustRegister(t, c, func(r di.Resolver) (serviceA, error) { _, err := di.Resolve[serviceB](r); return serviceA{}, err }, l)
		mustRegister(t, c, func(r di.Resolver) (serviceB, error) { _, err := di.Resolve[serviceA](r); return serviceB{}, err }, l)
		s := mustScope(t, c)
		_, err := di.Resolve[serviceA](s)
		checkError(t, err, di.ErrCycle)
		mustClose(t, s)
		mustClose(t, c)
	}
	for _, l := range []di.Lifecycle{di.Singleton, di.Scoped} {
		c := di.New()
		ready := make(chan struct{}, 2)
		release := make(chan struct{})
		mustRegister(t, c, func(r di.Resolver) (serviceA, error) {
			ready <- struct{}{}
			<-release
			_, err := di.Resolve[serviceB](r)
			return serviceA{}, err
		}, l)
		mustRegister(t, c, func(r di.Resolver) (serviceB, error) {
			ready <- struct{}{}
			<-release
			_, err := di.Resolve[serviceA](r)
			return serviceB{}, err
		}, l)
		s := mustScope(t, c)
		done := make(chan error, 2)
		go func() { _, err := di.Resolve[serviceA](s); done <- err }()
		go func() { _, err := di.Resolve[serviceB](s); done <- err }()
		for i := 0; i < 2; i++ {
			select {
			case <-ready:
			case <-time.After(2 * time.Second):
				close(release)
				t.Fatal("factory not reached")
			}
		}
		close(release)
		for i := 0; i < 2; i++ {
			select {
			case err := <-done:
				checkError(t, err, di.ErrCycle)
			case <-time.After(2 * time.Second):
				t.Fatal("concurrent cycle deadlocked")
			}
		}
		mustClose(t, s)
		mustClose(t, c)
	}
}

func TestCaptiveDependencyThroughTransient(t *testing.T) {
	c := di.New()
	mustRegister(t, c, func(di.Resolver) (serviceC, error) { return serviceC{}, nil }, di.Scoped)
	mustRegister(t, c, func(r di.Resolver) (serviceB, error) { _, err := di.Resolve[serviceC](r); return serviceB{}, err }, di.Transient)
	mustRegister(t, c, func(r di.Resolver) (serviceA, error) { _, err := di.Resolve[serviceB](r); return serviceA{}, err }, di.Singleton)
	s := mustScope(t, c)
	_, err := di.Resolve[serviceA](s)
	checkError(t, err, di.ErrCaptiveDependency)
	_ = mustResolve[serviceB](t, s)
	mustClose(t, s)
	mustClose(t, c)
}

func TestFailuresNilAndExpiredResolver(t *testing.T) {
	c := di.New()
	failure := errors.New("factory failure")
	var failed, panics, nilCalls int
	var escaped di.Resolver
	mustRegister(t, c, func(di.Resolver) (serviceA, error) { failed++; return serviceA{}, failure }, di.Singleton)
	mustRegister(t, c, func(di.Resolver) (serviceB, error) { panics++; panic("boom") }, di.Singleton)
	mustRegister(t, c, func(r di.Resolver) (named, error) { nilCalls++; escaped = r; return nil, nil }, di.Singleton)
	for i := 0; i < 3; i++ {
		_, err := di.Resolve[serviceA](c)
		checkError(t, err, failure)
		_, err = di.Resolve[serviceB](c)
		checkError(t, err, di.ErrFactoryPanic)
		v, err := di.Resolve[named](c)
		if v != nil || err != nil {
			t.Fatal(v, err)
		}
	}
	if failed != 1 || panics != 1 || nilCalls != 1 {
		t.Fatal(failed, panics, nilCalls)
	}
	_, err := di.Resolve[named](escaped)
	checkError(t, err, di.ErrResolverExpired)
	mustClose(t, c)
}

func TestCleanupOwnershipAndErrors(t *testing.T) {
	c := di.New()
	var order []string
	failure := errors.New("cleanup failure")
	if err := di.RegisterWithCleanup(c, func(di.Resolver) (serviceA, error) { return serviceA{}, nil }, func(serviceA) error { order = append(order, "singleton"); return nil }); err != nil {
		t.Fatal(err)
	}
	if err := di.RegisterWithCleanup(c, func(r di.Resolver) (serviceB, error) { _, err := di.Resolve[serviceA](r); return serviceB{}, err }, func(serviceB) error { order = append(order, "scoped dependency"); return failure }, di.RegisterOptions{}.WithLifecycle(di.Scoped)); err != nil {
		t.Fatal(err)
	}
	if err := di.RegisterWithCleanup(c, func(r di.Resolver) (serviceC, error) { _, err := di.Resolve[serviceB](r); return serviceC{}, err }, func(serviceC) error { order = append(order, "scoped consumer"); panic("cleanup panic") }, di.RegisterOptions{}.WithLifecycle(di.Scoped)); err != nil {
		t.Fatal(err)
	}
	s := mustScope(t, c)
	child, err := s.NewChildScope(di.ScopeOptions{}.WithInheritedInstances())
	if err != nil {
		t.Fatal(err)
	}
	_ = mustResolve[serviceC](t, child)
	mustClose(t, child)
	if len(order) != 0 {
		t.Fatal("child disposed inherited instances")
	}
	err = s.Close()
	checkError(t, err, failure)
	checkError(t, err, di.ErrCleanupPanic)
	checkError(t, s.Close(), failure)
	_, err = di.Resolve[serviceB](s)
	checkError(t, err, di.ErrClosed)
	mustClose(t, c)
	mustClose(t, c)
	if !reflect.DeepEqual(order, []string{"scoped consumer", "scoped dependency", "singleton"}) {
		t.Fatal(order)
	}
}

// A nested fresh entry and a transient intermediary must participate in
// concurrent wait-cycle detection, not just direct two-provider cycles.
func TestConcurrentNestedWaitCycle(t *testing.T) {
	c := di.New()
	ready := make(chan struct{}, 2)
	release := make(chan struct{})
	mustRegister(t, c, func(r di.Resolver) (serviceA, error) { _, err := di.Resolve[serviceB](r); return serviceA{}, err }, di.Singleton)
	mustRegister(t, c, func(r di.Resolver) (serviceB, error) {
		ready <- struct{}{}
		<-release
		_, err := di.Resolve[serviceC](r)
		return serviceB{}, err
	}, di.Transient)
	mustRegister(t, c, func(r di.Resolver) (serviceC, error) {
		ready <- struct{}{}
		<-release
		_, err := di.Resolve[serviceA](r)
		return serviceC{}, err
	}, di.Singleton)
	done := make(chan error, 2)
	go func() { _, err := di.Resolve[serviceA](c); done <- err }()
	go func() { _, err := di.Resolve[serviceC](c); done <- err }()
	for i := 0; i < 2; i++ {
		select {
		case <-ready:
		case <-time.After(2 * time.Second):
			close(release)
			t.Fatal("not ready")
		}
	}
	close(release)
	for i := 0; i < 2; i++ {
		select {
		case err := <-done:
			checkError(t, err, di.ErrCycle)
		case <-time.After(2 * time.Second):
			t.Fatal("nested wait cycle deadlocked")
		}
	}
	mustClose(t, c)
}

func TestFactoryGoexitPublishesFailure(t *testing.T) {
	c := di.New()
	started := make(chan struct{})
	mustRegister(t, c, func(di.Resolver) (int, error) { close(started); runtime.Goexit(); return 0, nil }, di.Singleton)
	exited := make(chan struct{})
	go func() { defer close(exited); _, _ = di.Resolve[int](c) }()
	<-started
	done := make(chan error, 1)
	go func() { _, err := di.Resolve[int](c); done <- err }()
	select {
	case err := <-done:
		checkError(t, err, di.ErrFactoryAborted)
	case <-time.After(2 * time.Second):
		t.Fatal("aborted factory stranded waiter")
	}
	<-exited
	mustClose(t, c)
}
