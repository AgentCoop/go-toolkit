package registry_test

import (
	"github.com/stretchr/testify/assert"
	"go-toolkit/pkg/patterns/registry"
	"testing"
)

func TestRegisterAndLookup(t *testing.T) {
	reg := registry.New[string, int]()

	reg.Register("a", 1)
	assert.Equal(t, 1, reg.Lookup("a"))
}

func TestRegisterDuplicatePanics(t *testing.T) {
	reg := registry.New[string, int]()

	reg.Register("x", 10)

	assert.PanicsWithError(t,
		"registry: item with key 'x' (type string) already registered",
		func() {
			reg.Register("x", 20)
		})
}

func TestLookupMissingPanics(t *testing.T) {
	reg := registry.New[string, int]()

	assert.PanicsWithError(t,
		"registry: item with key 'missing' (type string) not found",
		func() {
			reg.Lookup("missing")
		})
}

func TestLookupMissingSuppressed(t *testing.T) {
	reg := registry.New[string, int](
		registry.Options{}.WithSafeLookup(),
	)

	val := reg.Lookup("missing")
	assert.Equal(t, 0, val)
}

func TestCountAndRange(t *testing.T) {
	reg := registry.New[string, int]()

	reg.Register("a", 1)
	reg.Register("b", 2)

	assert.Equal(t, 2, reg.Count())

	var keys []string
	reg.Range(func(k string, v int) bool {
		keys = append(keys, k)
		return true
	})

	assert.ElementsMatch(t, []string{"a", "b"}, keys)
}

func TestRemove(t *testing.T) {
	reg := registry.New[string, int]()

	reg.Register("a", 1)
	assert.Equal(t, 1, reg.Count())

	reg.Remove("a")
	assert.Equal(t, 0, reg.Count())

	assert.Panics(t, func() {
		reg.Lookup("a")
	})
}
