// Package funcopt applies typed functional options.
package funcopt

// Option configures a value of T.
type Option[T any] func(*T)

// Apply applies options in order to target.
func Apply[T any](target *T, opts ...Option[T]) {
	for _, opt := range opts {
		opt(target)
	}
}
