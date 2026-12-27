package cor

// NextFn invokes the remainder of the current execution. A handler can omit
// the call to short-circuit, return its error, or perform work before and after
// invoking it. Call it synchronously within the handler; calling it repeatedly
// executes the remainder repeatedly.
type NextFn func() error

// ElementHandler handles a request and supplies its registration key.
// Key is evaluated once per registration. Callback may run concurrently for
// different requests; handlers must protect any shared mutable state.
type ElementHandler[R any, K comparable] interface {
	Key() K
	Callback(next NextFn, request R) error
}

// FuncHandler adapts an ordinary function to ElementHandler. ID identifies the
// handler; Handle implements the callback. A nil Handle is invalid.
type FuncHandler[R any, K comparable] struct {
	ID     K
	Handle func(NextFn, R) error
}

// Key returns the handler's registration key.
func (h FuncHandler[R, K]) Key() K { return h.ID }

// Callback invokes Handle, or returns ErrNilHandler if Handle is nil.
func (h FuncHandler[R, K]) Callback(next NextFn, request R) error {
	if h.Handle == nil {
		return ErrNilHandler
	}
	return h.Handle(next, request)
}
