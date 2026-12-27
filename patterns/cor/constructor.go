package cor

import "go-toolkit/lang/funcopt"

// Options configures chain execution.
type Options struct {
	reverseOrder bool
}

// WithReverseOrder reverses the complete topological order at execution time.
// Registration constraints still refer to the normal (forward) order.
func (Options) WithReverseOrder() funcopt.Option[Options] {
	return func(o *Options) { o.reverseOrder = true }
}

// New creates an empty, optionally configured chain. The zero value of Chain
// is also usable and executes handlers in forward order.
func New[R any, K comparable](opts ...funcopt.Option[Options]) *Chain[R, K] {
	c := &Chain[R, K]{}
	funcopt.Apply(&c.opts, opts...)
	return c
}
