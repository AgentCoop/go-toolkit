package cor_test

import (
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go-toolkit/algo/graphs/topsort"
	"go-toolkit/patterns/cor"
)

type elementKey string

var (
	keyA = elementKey("keyA")
	keyB = elementKey("keyB")
	keyC = elementKey("keyC")
	keyD = elementKey("keyD")
	keyE = elementKey("keyE")
	keyF = elementKey("keyF")
)

type request struct {
	str     string
	counter int
}

type element struct {
	key elementKey
	val string
	brk bool
	err error
}

type callbackElement struct {
	key elementKey
	cb  func(next cor.NextFn, r *request) error
}

func (e *element) Key() elementKey {
	return e.key
}

func (e *callbackElement) Key() elementKey {
	return e.key
}

func (h *element) Callback(next cor.NextFn, r *request) error {
	r.str += h.val
	r.counter++
	if h.err != nil {
		return h.err
	}
	if !h.brk {
		return next()
	}
	return nil
}

func (h *callbackElement) Callback(next cor.NextFn, r *request) error {
	return h.cb(next, r)
}

func TestChainOperations(t *testing.T) {
	t.Run("NewObject chain", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		assert.Equal(t, 0, chain.Length())
	})

	t.Run("Append handlers", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(&element{val: "a", key: keyA}, &element{val: "b", key: keyB}))
		assert.Equal(t, 2, chain.Length())
	})

	t.Run("InsertAfter with empty chain", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.InsertAfter(keyB, &element{val: "a", key: keyA}))
		assert.Equal(t, 1, chain.Length())
	})

	t.Run("InsertBefore with empty chain", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.InsertBefore(keyB, &element{val: "a", key: keyA}))
		assert.Equal(t, 1, chain.Length())
	})
}

func TestHandlerOrdering(t *testing.T) {
	t.Run("Basic ordering", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(&element{val: "a", key: keyA}, &element{val: "b", key: keyB}))

		req := &request{}
		err := chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "ab", req.str)
	})

	t.Run("InsertAfter ordering", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(&element{val: "a", key: keyA}))
		require.NoError(t, chain.InsertAfter(keyA, &element{val: "b", key: keyB}))
		require.NoError(t, chain.InsertAfter(keyB, &element{val: "c", key: keyC}))

		req := &request{}
		err := chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "abc", req.str)
	})

	t.Run("InsertBefore ordering", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(&element{val: "c", key: keyC}))
		require.NoError(t, chain.InsertBefore(keyC, &element{val: "b", key: keyB}))
		require.NoError(t, chain.InsertBefore(keyB, &element{val: "a", key: keyA}))
		require.NoError(t, chain.InsertAfter(keyC, &element{val: "d", key: keyD}))

		req := &request{}
		err := chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "abcd", req.str)
	})

	t.Run("InsertAfter invalidates cached ordering", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(&element{val: "a", key: keyA}))

		req := &request{}
		err := chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "a", req.str)

		err = chain.InsertAfter(keyA, &element{val: "b", key: keyB})
		require.NoError(t, err)

		req = &request{}
		err = chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "ab", req.str)
	})

	t.Run("InsertBefore invalidates cached ordering", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(&element{val: "b", key: keyB}))

		req := &request{}
		err := chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "b", req.str)

		err = chain.InsertBefore(keyB, &element{val: "a", key: keyA})
		require.NoError(t, err)

		req = &request{}
		err = chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "ab", req.str)
	})

	t.Run("Reverse ordering", func(t *testing.T) {
		chain := cor.New[*request, elementKey](cor.Options{}.WithReverseOrder())
		require.NoError(t, chain.Append(&element{val: "a", key: keyA}, &element{val: "b", key: keyB}, &element{val: "c", key: keyC}))

		req := &request{}
		err := chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "cba", req.str)
	})
}

func TestChainBehavior(t *testing.T) {
	t.Run("Break chain execution", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(
			&element{val: "a", key: keyA},
			&element{val: "b", key: keyB, brk: true},
			&element{val: "c", key: keyC},
		))

		req := &request{}
		err := chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "ab", req.str)
		assert.Equal(t, 2, req.counter)
	})

	t.Run("Error propagation", func(t *testing.T) {
		testErr := errors.New("element error")
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(
			&element{val: "a", key: keyA},
			&element{val: "b", key: keyB, err: testErr},
			&element{val: "c", key: keyC},
		))

		req := &request{}
		err := chain.PassThrough(req)
		assert.Equal(t, testErr, err)
		assert.Equal(t, "ab", req.str)
		assert.Equal(t, 2, req.counter)
	})

	t.Run("Empty chain", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		req := &request{str: "initial"}
		err := chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "initial", req.str)
	})

	t.Run("Handler can mutate chain without deadlock", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		mutated := false
		err := chain.Append(&callbackElement{
			key: keyA,
			cb: func(next cor.NextFn, r *request) error {
				r.str += "a"
				if mutated {
					return next()
				}
				mutated = true
				return chain.Append(&element{val: "b", key: keyB})
			},
		})
		require.NoError(t, err)

		done := make(chan error, 1)
		req := &request{}
		go func() {
			done <- chain.PassThrough(req)
		}()

		select {
		case err := <-done:
			require.NoError(t, err)
			assert.Equal(t, "a", req.str)
		case <-time.After(time.Second):
			t.Fatal("PassThrough deadlocked while handler mutated the chain")
		}

		req = &request{}
		err = chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "ab", req.str)
	})
}

func TestChainJoining(t *testing.T) {
	t.Run("Join multiple chains", func(t *testing.T) {
		chain1 := cor.New[*request, elementKey]()
		chain2 := cor.New[*request, elementKey]()
		chain3 := cor.New[*request, elementKey]()

		require.NoError(t, chain1.Append(&element{key: keyA, val: "a"}, &element{key: keyB, val: "b"}))
		require.NoError(t, chain2.Append(&element{key: keyC, val: "c"}, &element{key: keyD, val: "d"}))
		require.NoError(t, chain3.Append(&element{key: keyE, val: "e"}, &element{key: keyF, val: "f"}))

		joined, err := chain1.Join(chain2, chain3)
		require.NoError(t, err)
		assert.Equal(t, 6, joined.Length())

		req := &request{}
		err = joined.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "abcdef", req.str)
	})

	t.Run("Join with empty chains", func(t *testing.T) {
		chain1 := cor.New[*request, elementKey]()
		chain2 := cor.New[*request, elementKey]()
		require.NoError(t, chain1.Append(&element{key: keyA, val: "a"}))

		joined, err := chain1.Join(chain2)
		require.NoError(t, err)
		assert.Equal(t, 1, joined.Length())

		req := &request{}
		err = joined.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "a", req.str)
	})

	t.Run("Join with reverse ordering", func(t *testing.T) {
		chain1 := cor.New[*request, elementKey]()
		chain2 := cor.New[*request, elementKey](cor.Options{}.WithReverseOrder())
		require.NoError(t, chain1.Append(&element{key: keyA, val: "a"}, &element{key: keyB, val: "b"}))
		require.NoError(t, chain2.Append(&element{key: keyC, val: "c"}, &element{key: keyD, val: "d"}))

		joined, err := chain1.Join(chain2)
		require.NoError(t, err)
		req := &request{}
		err = joined.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "abcd", req.str)
	})
}

func TestEdgeCases(t *testing.T) {
	t.Run("InsertBefore with self-cycle", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(&element{val: "b", key: keyB}))
		err := chain.InsertBefore(keyA, &element{val: "a", key: keyA})
		require.ErrorIs(t, err, topsort.ErrCycleDetected)
		assert.Equal(t, 1, chain.Length())
		req := &request{}
		require.NoError(t, chain.PassThrough(req))
		assert.Equal(t, "b", req.str)
	})

	t.Run("InsertAfter with self-cycle", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		err := chain.InsertAfter(keyA, &element{val: "a", key: keyA})
		require.ErrorIs(t, err, topsort.ErrCycleDetected)
		assert.Equal(t, 0, chain.Length())
		require.NoError(t, chain.Validate())
	})

	t.Run("Forward reference is resolved by later registration", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.InsertAfter(keyB, &element{val: "a", key: keyA}))
		assert.Equal(t, 1, chain.Length())
		req := &request{}
		require.ErrorIs(t, chain.PassThrough(req), cor.ErrMissingHandler)
		assert.Empty(t, req.str)
		require.NoError(t, chain.Append(&element{val: "b", key: keyB}))
		require.NoError(t, chain.PassThrough(req))
		assert.Equal(t, "ba", req.str)
	})

	t.Run("Forward reference cycle is rejected atomically", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.InsertAfter(keyC, &element{val: "a", key: keyA}))
		require.NoError(t, chain.InsertAfter(keyA, &element{val: "b", key: keyB}))
		err := chain.InsertAfter(keyB, &element{val: "c", key: keyC})
		require.ErrorIs(t, err, cor.ErrCycleDetected)
		assert.Equal(t, 2, chain.Length())
		require.NoError(t, chain.Append(&element{val: "c", key: keyC}))
		req := &request{}
		require.NoError(t, chain.PassThrough(req))
		assert.Equal(t, "cab", req.str)
	})

	t.Run("Duplicate handler key returns error", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		err := chain.Append(&element{val: "a", key: keyA})
		require.NoError(t, err)

		err = chain.Append(&element{val: "duplicate", key: keyA})
		require.ErrorIs(t, err, topsort.ErrDuplicateNode)

		req := &request{}
		err = chain.PassThrough(req)
		require.NoError(t, err)
		assert.Equal(t, "a", req.str)
	})

	t.Run("Nil element in Append", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(&element{val: "a", key: keyA}, nil, &element{val: "b", key: keyB}))
		assert.Equal(t, 2, chain.Length()) // Nil element should be skipped
	})

	t.Run("Join nil chains", func(t *testing.T) {
		chain := cor.New[*request, elementKey]()
		require.NoError(t, chain.Append(&element{val: "a", key: keyA}))
		joined, err := chain.Join(nil)
		require.NoError(t, err)
		assert.Equal(t, 1, joined.Length())
	})
}
