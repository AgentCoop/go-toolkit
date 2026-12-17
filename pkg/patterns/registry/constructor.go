package registry

import "go-toolkit/pkg/lang/funcopt"

// New creates a configured Registry instance.
// Options can be passed to modify default behavior:
//   - WithSafeLookup() prevents Lookup from panicking on missing keys
func New[K comparable, V any](opts ...funcopt.Option) Interface[K, V] {
	r := &registry[K, V]{}
	funcopt.New(opts).Apply(&r.opts) // Apply functional options
	return r
}

// Options configures Registry behavior
type Options struct {
	safeLookup    bool // returns zero value instead of panicking
	allowOverride bool
}

func (Options) WithSafeLookup() funcopt.Option {
	return func(o any) {
		o.(*Options).safeLookup = true
	}
}

// WithAllowOverride configures the registry to allow overriding existing items.
// By default, registering an item with a duplicate key will panic.
// Enabling this option allows later registrations to replace existing entries
// without error.
func (Options) WithAllowOverride() funcopt.Option {
	return func(o any) {
		o.(*Options).allowOverride = true
	}
}
