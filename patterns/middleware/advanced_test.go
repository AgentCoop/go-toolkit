package middleware_test

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"go-toolkit/patterns/cor"
	"go-toolkit/patterns/middleware"

	"github.com/stretchr/testify/require"
)

type trace []string

func step(id string) middleware.FuncElement[*trace, string] {
	return middleware.FuncElement[*trace, string]{
		ID: id,
		Request: func(next cor.NextFn, p *trace) error {
			*p = append(*p, "req:"+id)
			return next()
		},
		Response: func(next cor.NextFn, p *trace) error {
			*p = append(*p, "resp:"+id)
			return next()
		},
	}
}

func assertOrder(t *testing.T, m *middleware.Middleware[*trace, string], wantReq, wantResp []string) {
	t.Helper()
	keys, err := m.RequestKeys()
	require.NoError(t, err)
	require.Equal(t, wantReq, keys)
	keys, err = m.ResponseKeys()
	require.NoError(t, err)
	require.Equal(t, wantResp, keys)
	var expected, actual trace
	for _, id := range wantReq {
		expected = append(expected, "req:"+id)
	}
	for _, id := range wantResp {
		expected = append(expected, "resp:"+id)
	}
	require.NoError(t, m.PassThroughRequestChain(&actual))
	require.NoError(t, m.PassThroughResponseChain(&actual))
	require.Equal(t, expected, actual)
}

func TestZeroValueAndOppositeOrdering(t *testing.T) {
	var zero middleware.Middleware[*trace, string]
	require.True(t, zero.IsServer())
	require.Zero(t, zero.Length())
	require.NoError(t, zero.Validate())
	assertOrder(t, &zero, []string{}, []string{})
	for _, server := range []bool{true, false} {
		m := middleware.New[*trace, string](server)
		require.Equal(t, server, m.IsServer())
		require.NoError(t, m.Add(step("b")))
		require.NoError(t, m.InsertBefore("b", step("a")))
		require.NoError(t, m.InsertAfter("b", step("c")))
		fwd, rev := []string{"a", "b", "c"}, []string{"c", "b", "a"}
		if server {
			assertOrder(t, m, fwd, rev)
		} else {
			assertOrder(t, m, rev, fwd)
		}
		keys, err := m.RequestKeys()
		require.NoError(t, err)
		keys[0] = "changed"
		if server {
			assertOrder(t, m, fwd, rev)
		} else {
			assertOrder(t, m, rev, fwd)
		}
	}
}

func TestRegistrationAtomicityAndErrors(t *testing.T) {
	m := middleware.New[*trace, string](true)
	require.NoError(t, m.Add())
	require.NoError(t, m.Add(step("a")))
	require.NoError(t, m.Validate())
	for _, err := range []error{
		m.Add(step("b"), step("a")),
		m.Add(step("b"), step("b")),
		m.InsertBefore("b", step("a")),
	} {
		require.ErrorIs(t, err, middleware.ErrChainBuildingFailed)
		require.ErrorIs(t, err, cor.ErrDuplicateKey)
	}
	var nilElement *middleware.FuncElement[*trace, string]
	for _, err := range []error{
		m.Add(step("b"), nil),
		m.Add(nilElement),
		m.InsertBefore("a", nil),
		m.InsertAfter("a", nilElement),
	} {
		require.ErrorIs(t, err, middleware.ErrChainBuildingFailed)
		require.ErrorIs(t, err, cor.ErrNilHandler)
	}
	require.Equal(t, 1, m.Length())
	assertOrder(t, m, []string{"a"}, []string{"a"})

	invalid := middleware.New[int, any](false)
	require.ErrorIs(t, invalid.Add(middleware.FuncElement[int, any]{ID: []int{1}}), cor.ErrInvalidKey)
	require.ErrorIs(t, invalid.Add(middleware.FuncElement[int, any]{ID: math.NaN()}), cor.ErrInvalidKey)
	require.ErrorIs(t, invalid.InsertAfter([]int{1}, middleware.FuncElement[int, any]{ID: "a"}), cor.ErrInvalidKey)
	require.Zero(t, invalid.Length())
}

func TestForwardReferencesAndCycles(t *testing.T) {
	m := middleware.New[*trace, string](true)
	require.NoError(t, m.InsertAfter("b", step("a")))
	require.Equal(t, 1, m.Length())
	require.ErrorIs(t, m.Validate(), cor.ErrMissingHandler)
	_, err := m.RequestKeys()
	require.ErrorIs(t, err, cor.ErrMissingHandler)
	_, err = m.ResponseKeys()
	require.ErrorIs(t, err, cor.ErrMissingHandler)
	var p trace
	require.ErrorIs(t, m.PassThroughRequestChain(&p), cor.ErrMissingHandler)
	require.ErrorIs(t, m.PassThroughResponseChain(&p), cor.ErrMissingHandler)
	require.Empty(t, p)
	require.ErrorIs(t, m.InsertAfter("a", step("b")), cor.ErrCycleDetected)
	require.ErrorIs(t, m.InsertBefore("c", step("c")), cor.ErrCycleDetected)
	require.Equal(t, 1, m.Length())
	require.NoError(t, m.Add(step("b")))
	assertOrder(t, m, []string{"b", "a"}, []string{"a", "b"})
}

func TestSeparatePhasesShortCircuitAndUnwinding(t *testing.T) {
	m := middleware.New[*trace, string](true)
	sentinel := errors.New("response error")
	require.NoError(t, m.Add(
		step("a"),
		middleware.FuncElement[*trace, string]{
			ID: "b",
			Request: func(next cor.NextFn, p *trace) error {
				*p = append(*p, "stop")
				return nil
			},
			Response: func(next cor.NextFn, p *trace) error {
				*p = append(*p, "error")
				return sentinel
			},
		},
		middleware.FuncElement[*trace, string]{
			ID: "c",
			Response: func(next cor.NextFn, p *trace) error {
				*p = append(*p, "before")
				err := next()
				*p = append(*p, "after")
				return err
			},
		},
	))
	var p trace
	require.NoError(t, m.PassThroughRequestChain(&p))
	require.Equal(t, trace{"req:a", "stop"}, p)
	p = nil
	require.ErrorIs(t, m.PassThroughResponseChain(&p), sentinel)
	require.Equal(t, trace{"before", "error", "after"}, p)
}

func TestFuncElementOptionalPhases(t *testing.T) {
	m := middleware.New[*trace, string](true)
	require.NoError(t, m.Add(
		middleware.FuncElement[*trace, string]{ID: "request-only", Request: func(next cor.NextFn, p *trace) error {
			*p = append(*p, "request")
			return next()
		}},
		middleware.FuncElement[*trace, string]{ID: "noop"},
		middleware.FuncElement[*trace, string]{ID: "response-only", Response: func(next cor.NextFn, p *trace) error {
			*p = append(*p, "response")
			return next()
		}},
	))
	var p trace
	require.NoError(t, m.PassThroughRequestChain(&p))
	require.NoError(t, m.PassThroughResponseChain(&p))
	require.Equal(t, trace{"request", "response"}, p)
}

type keyCounter struct {
	middleware.FuncElement[*trace, string]
	calls atomic.Int32
	m     *middleware.Middleware[*trace, string]
}

func (e *keyCounter) Key() string {
	e.calls.Add(1)
	_ = e.m.Length() // User code must run outside registration locks.
	return e.ID
}

func TestKeyCapturedOnce(t *testing.T) {
	m := middleware.New[*trace, string](true)
	el := &keyCounter{FuncElement: step("a"), m: m}
	require.NoError(t, m.Add(el))
	require.Equal(t, int32(1), el.calls.Load())
	assertOrder(t, m, []string{"a"}, []string{"a"})
	clone := m.Clone()
	joined, err := m.Join(nil)
	require.NoError(t, err)
	assertOrder(t, clone, []string{"a"}, []string{"a"})
	assertOrder(t, joined, []string{"a"}, []string{"a"})
	require.Equal(t, int32(1), el.calls.Load())
}

func TestCloneJoinAndRole(t *testing.T) {
	a := middleware.New[*trace, string](false)
	b := middleware.New[*trace, string](true)
	require.NoError(t, a.InsertBefore("b", step("a")))
	require.NoError(t, b.Add(step("b")))
	clone := a.Clone()
	require.False(t, clone.IsServer())
	require.NoError(t, clone.Add(step("b")))
	require.ErrorIs(t, a.Validate(), cor.ErrMissingHandler)
	combined, err := a.Join(nil, b)
	require.NoError(t, err)
	require.False(t, combined.IsServer())
	assertOrder(t, combined, []string{"b", "a"}, []string{"a", "b"})
	require.NoError(t, b.Add(step("c")))
	require.NoError(t, a.Add(step("d")))
	require.NoError(t, combined.InsertAfter("b", step("e")))
	assertOrder(t, clone, []string{"b", "a"}, []string{"a", "b"})
	assertOrder(t, combined, []string{"e", "b", "a"}, []string{"a", "b", "e"})
	require.Equal(t, 2, a.Length())
	require.Equal(t, 2, b.Length())
}

func TestJoinConflicts(t *testing.T) {
	a := middleware.New[*trace, string](true)
	b := middleware.New[*trace, string](false)
	require.NoError(t, a.Add(step("a")))
	require.NoError(t, b.Add(step("a")))
	combined, err := a.Join(b)
	require.Nil(t, combined)
	require.ErrorIs(t, err, middleware.ErrChainBuildingFailed)
	require.ErrorIs(t, err, cor.ErrDuplicateKey)
	combined, err = a.Join(a)
	require.Nil(t, combined)
	require.ErrorIs(t, err, cor.ErrDuplicateKey)
	assertOrder(t, a, []string{"a"}, []string{"a"})
	assertOrder(t, b, []string{"a"}, []string{"a"})

	left := middleware.New[*trace, string](true)
	right := middleware.New[*trace, string](false)
	require.NoError(t, left.InsertBefore("b", step("a")))
	require.NoError(t, right.InsertBefore("a", step("b")))
	combined, err = left.Join(right)
	require.Nil(t, combined)
	require.ErrorIs(t, err, cor.ErrCycleDetected)
	require.ErrorIs(t, left.Validate(), cor.ErrMissingHandler)
	require.ErrorIs(t, right.Validate(), cor.ErrMissingHandler)
}

func TestCallbackMutationUsesSnapshot(t *testing.T) {
	for _, server := range []bool{true, false} {
		m := middleware.New[*trace, string](server)
		mutated := false
		require.NoError(t, m.Add(middleware.FuncElement[*trace, string]{
			ID: "a",
			Request: func(next cor.NextFn, p *trace) error {
				*p = append(*p, "req:a")
				if !mutated {
					mutated = true
					if err := m.Add(step("b")); err != nil {
						return err
					}
				}
				return next()
			},
			Response: step("a").Response,
		}))
		var p trace
		done := make(chan error, 1)
		go func() { done <- m.PassThroughRequestChain(&p) }()
		select {
		case err := <-done:
			require.NoError(t, err)
		case <-time.After(5 * time.Second):
			t.Fatal("registration deadlocked in callback")
		}
		require.Equal(t, trace{"req:a"}, p)
		// The separate response phase sees the new registration.
		p = nil
		require.NoError(t, m.PassThroughResponseChain(&p))
		if server {
			require.Equal(t, trace{"resp:b", "resp:a"}, p)
		} else {
			require.Equal(t, trace{"resp:a", "resp:b"}, p)
		}
	}
}

func TestConcurrentModificationAndExecution(t *testing.T) {
	var m middleware.Middleware[int, int]
	other := middleware.New[int, int](false)
	require.NoError(t, other.Add(middleware.FuncElement[int, int]{ID: -1}))
	start := make(chan struct{})
	errs := make(chan error, 6)
	var wg sync.WaitGroup
	run := func(fn func() error) {
		wg.Add(1)
		go func() { defer wg.Done(); <-start; errs <- fn() }()
	}
	for worker := 0; worker < 2; worker++ {
		run(func() error {
			for i := 0; i < 50; i++ {
				if err := m.Add(middleware.FuncElement[int, int]{ID: worker*50 + i}); err != nil {
					return err
				}
			}
			return nil
		})
	}
	for reader := 0; reader < 3; reader++ {
		run(func() error {
			for i := 0; i < 40; i++ {
				if err := m.PassThroughRequestChain(i); err != nil {
					return err
				}
				if err := m.PassThroughResponseChain(i); err != nil {
					return err
				}
				joined, err := m.Join(other)
				if err != nil {
					return err
				}
				req, err := joined.RequestKeys()
				if err != nil {
					return err
				}
				resp, err := joined.ResponseKeys()
				if err != nil {
					return err
				}
				slices.Reverse(resp)
				if !slices.Equal(req, resp) {
					return errors.New("phase key order mismatch")
				}
			}
			return nil
		})
	}
	run(func() error {
		for i := 0; i < 40; i++ {
			joined, err := other.Join(&m)
			if err != nil {
				return err
			}
			if err := joined.Validate(); err != nil {
				return err
			}
		}
		return nil
	})
	close(start)
	finished := make(chan struct{})
	go func() { wg.Wait(); close(finished) }()
	select {
	case <-finished:
	case <-time.After(10 * time.Second):
		t.Fatal("concurrent operations did not finish")
	}
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
	require.Equal(t, 100, m.Length())
}

func BenchmarkMiddleware(b *testing.B) {
	for _, size := range []int{0, 1, 8, 64} {
		for _, response := range []bool{false, true} {
			b.Run(fmt.Sprintf("handlers=%d/response=%t", size, response), func(b *testing.B) {
				m := middleware.New[int, int](true)
				elements := make([]middleware.ElementInterface[int, int], size)
				for i := range elements {
					elements[i] = middleware.FuncElement[int, int]{ID: i}
				}
				require.NoError(b, m.Add(elements...))
				require.NoError(b, m.Validate())
				run := m.PassThroughRequestChain
				if response {
					run = m.PassThroughResponseChain
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if err := run(i); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
