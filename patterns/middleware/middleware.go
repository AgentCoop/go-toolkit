// Package middleware implements paired request and response processing using a
// single keyed chain of responsibility.
package middleware

import (
	"errors"
	"fmt"
	"reflect"
	"slices"
	"sync"

	"go-toolkit/patterns/cor"
)

// ErrChainBuildingFailed identifies failed registration or composition. The
// underlying cor error is also preserved for more specific errors.Is checks.
var ErrChainBuildingFailed = errors.New("middleware: chain building failed")

// invocation selects a phase without altering the shared registration graph.
type invocation[P any] struct {
	payload  P
	response bool
}

// elementAdapter registers a single middleware element with the shared chain.
type elementAdapter[P any, K comparable] struct {
	element ElementInterface[P, K]
}

func (a elementAdapter[P, K]) Key() K { return a.element.Key() }

func (a elementAdapter[P, K]) Callback(next cor.NextFn, call invocation[P]) error {
	if call.response {
		return a.element.ResponseHandler(next, call.payload)
	}
	return a.element.RequestHandler(next, call.payload)
}

// Middleware executes independent request and response phases in opposite
// orders. Its zero value is a server pipeline. All methods are safe for
// concurrent use; do not copy it after first use. Callbacks run without chain
// locks and must protect their own shared state. Each phase captures its own
// immutable execution snapshot.
type Middleware[P any, K comparable] struct {
	once   sync.Once
	chain  *cor.Chain[invocation[P], K]
	client bool
}

func (m *Middleware[P, K]) pipeline() *cor.Chain[invocation[P], K] {
	m.once.Do(func() {
		if m.chain == nil {
			m.chain = cor.New[invocation[P], K]()
		}
	})
	return m.chain
}

func buildError(err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("%w: %w", ErrChainBuildingFailed, err)
}

// adapt rejects nil and typed-nil elements before the wrapper can call Key.
func adapt[P any, K comparable](el ElementInterface[P, K]) (cor.ElementHandler[invocation[P], K], error) {
	if el == nil {
		return nil, cor.ErrNilHandler
	}
	v := reflect.ValueOf(el)
	switch v.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		if v.IsNil() {
			return nil, cor.ErrNilHandler
		}
	}
	return elementAdapter[P, K]{element: el}, nil
}

// IsServer reports whether requests run in forward dependency order and
// responses in reverse order.
func (m *Middleware[P, K]) IsServer() bool { return !m.client }

// Add atomically registers a batch of elements for both phases. Duplicate,
// invalid or nil elements cause the whole batch to be rejected. Unlike cor's
// Append, nil middleware elements are errors, not silently skipped.
func (m *Middleware[P, K]) Add(elements ...ElementInterface[P, K]) error {
	if len(elements) == 0 {
		return nil
	}
	handlers := make([]cor.ElementHandler[invocation[P], K], 0, len(elements))
	for _, el := range elements {
		h, err := adapt(el)
		if err != nil {
			return buildError(err)
		}
		handlers = append(handlers, h)
	}
	return buildError(m.pipeline().Append(handlers...))
}

// InsertAfter registers el with the constraint that target precedes it in
// forward (server request/client response) order. The target may be registered
// later. A failed operation leaves both phases unchanged.
func (m *Middleware[P, K]) InsertAfter(target K, el ElementInterface[P, K]) error {
	h, err := adapt(el)
	if err != nil {
		return buildError(err)
	}
	return buildError(m.pipeline().InsertAfter(target, h))
}

// InsertBefore is like InsertAfter but requires el to precede target in
// forward order, not necessarily immediately.
func (m *Middleware[P, K]) InsertBefore(target K, el ElementInterface[P, K]) error {
	h, err := adapt(el)
	if err != nil {
		return buildError(err)
	}
	return buildError(m.pipeline().InsertBefore(target, h))
}

// Length returns the number of registered elements, excluding placeholders.
func (m *Middleware[P, K]) Length() int { return m.pipeline().Length() }

// Validate checks whether all ordering references have been resolved. It
// does not execute either phase.
func (m *Middleware[P, K]) Validate() error { return m.pipeline().Validate() }

// RequestKeys returns a detached slice of keys in request execution order,
// or an ordering error if the pipeline is not ready.
func (m *Middleware[P, K]) RequestKeys() ([]K, error) {
	keys, err := m.pipeline().Keys()
	if err == nil && m.client {
		slices.Reverse(keys)
	}
	return keys, err
}

// ResponseKeys returns a detached slice of keys in response execution order,
// or an ordering error if the pipeline is not ready.
func (m *Middleware[P, K]) ResponseKeys() ([]K, error) {
	keys, err := m.pipeline().Keys()
	if err == nil && !m.client {
		slices.Reverse(keys)
	}
	return keys, err
}

// PassThroughRequestChain runs request handlers only. Callback errors are
// returned unchanged unless a handler explicitly transforms them.
func (m *Middleware[P, K]) PassThroughRequestChain(payload P) error {
	call := invocation[P]{payload: payload}
	c := m.pipeline()
	if m.client {
		return c.PassThroughReverse(call)
	}
	return c.PassThrough(call)
}

// PassThroughResponseChain runs response handlers only. Its execution order
// is opposite to request order. No request phase is executed implicitly.
func (m *Middleware[P, K]) PassThroughResponseChain(payload P) error {
	call := invocation[P]{payload: payload, response: true}
	c := m.pipeline()
	if m.client {
		return c.PassThrough(call)
	}
	return c.PassThroughReverse(call)
}

// Clone returns an independent structural copy with the same role. Element
// implementations and their captured state remain shared.
func (m *Middleware[P, K]) Clone() *Middleware[P, K] {
	return &Middleware[P, K]{chain: m.pipeline().Clone(), client: m.client}
}

// Join merges independently captured snapshots into a new pipeline. Nil
// inputs are skipped. The receiver's server/client role governs the result;
// inputs may have either role. Duplicate keys and combined cycles are errors.
// Forward references may resolve across inputs or by later registration.
func (m *Middleware[P, K]) Join(others ...*Middleware[P, K]) (*Middleware[P, K], error) {
	chains := make([]*cor.Chain[invocation[P], K], 0, len(others))
	for _, other := range others {
		if other != nil {
			chains = append(chains, other.pipeline())
		}
	}
	combined, err := m.pipeline().Join(chains...)
	if err != nil {
		return nil, buildError(err)
	}
	return &Middleware[P, K]{chain: combined, client: m.client}, nil
}
