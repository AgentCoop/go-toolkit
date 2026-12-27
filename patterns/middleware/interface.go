package middleware

import "go-toolkit/patterns/cor"

// ElementInterface is the input contract for a keyed middleware element.
// Both phases have the same registration key and ordering constraints. Key
// is evaluated once per registration. The phase handlers can execute
// concurrently and must synchronize shared state themselves.
type ElementInterface[P any, K comparable] interface {
	// Key returns the unique registration key of the element.
	Key() K

	// RequestHandler processes a request; next invokes the rest of the
	// request chain. Omitting next short-circuits that phase.
	RequestHandler(next cor.NextFn, request P) error

	// ResponseHandler processes a response; next invokes the rest of the
	// response chain. Omitting next short-circuits that phase.
	ResponseHandler(next cor.NextFn, response P) error
}

// Key is a named key for consumers that prefer struct or pointer identities.
// When used as *Key, uniqueness is determined by pointer identity, not Name.
type Key struct{ Name string }

// FuncElement adapts functions into an ElementInterface. A nil Request or
// Response function transparently calls next in that phase, which allows
// elements to implement only the phase they need.
type FuncElement[P any, K comparable] struct {
	ID       K
	Request  func(cor.NextFn, P) error
	Response func(cor.NextFn, P) error
}

// Key returns the element's registration key.
func (e FuncElement[P, K]) Key() K { return e.ID }

// RequestHandler invokes Request or passes through when it is nil.
func (e FuncElement[P, K]) RequestHandler(next cor.NextFn, payload P) error {
	if e.Request == nil {
		return next()
	}
	return e.Request(next, payload)
}

// ResponseHandler invokes Response or passes through when it is nil.
func (e FuncElement[P, K]) ResponseHandler(next cor.NextFn, payload P) error {
	if e.Response == nil {
		return next()
	}
	return e.Response(next, payload)
}
