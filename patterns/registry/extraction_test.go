package registry_test

import (
	"go-toolkit/patterns/registry"
	"sync"
	"sync/atomic"
	"testing"
)

func TestConcurrentTryRegisterAndNil(t *testing.T) {
	r := registry.New[string, any]()
	var wg sync.WaitGroup
	var count atomic.Int32
	for i := 0; i < 64; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if r.TryRegister("key", nil) {
				count.Add(1)
			}
		}()
	}
	wg.Wait()
	if count.Load() != 1 || r.Count() != 1 {
		t.Fatal(count.Load(), r.Count())
	}
	if v, ok := r.Find("key"); v != nil || !ok {
		t.Fatal(v, ok)
	}
	if _, ok := r.Find("missing"); ok {
		t.Fatal("unexpected key")
	}
	if v := r.Lookup("key"); v != nil {
		t.Fatal(v)
	}
	r.Range(func(k string, v any) bool {
		if k != "key" || v != nil {
			t.Fatal(k, v)
		}
		return true
	})
}

func TestConcreteRegistryOptions(t *testing.T) {
	var r registry.Registry[string, int]
	if !r.TryRegister("x", 1) {
		t.Fatal("zero value registry")
	}
	configured := registry.New[string, int](registry.Options{}.WithSafeLookup(), registry.Options{}.WithAllowOverride())
	configured.Register("x", 1)
	configured.Register("x", 2)
	if configured.Lookup("x") != 2 || configured.Lookup("absent") != 0 {
		t.Fatal("typed options")
	}
}
