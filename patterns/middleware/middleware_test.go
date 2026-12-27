package middleware_test

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go-toolkit/patterns/cor"
	"go-toolkit/patterns/middleware"
)

type testPayload struct {
	value string
}

type testKey string

// testElement implements middleware.ElementInterface
type testElement struct {
	key       testKey
	reqCalled bool
	resCalled bool
	Callback  func(next cor.NextFn, req testPayload) error
}

func (t *testElement) Key() testKey {
	return t.key
}

func (t *testElement) RequestHandler(next cor.NextFn, req testPayload) error {
	t.reqCalled = true
	if t.Callback != nil {
		return t.Callback(next, req)
	}
	return next()
}

func (t *testElement) ResponseHandler(next cor.NextFn, res testPayload) error {
	t.resCalled = true
	if t.Callback != nil {
		return t.Callback(next, res)
	}
	return next()
}

type errorElement struct {
	testElement
	err error
}

func (e *errorElement) RequestHandler(next cor.NextFn, payload testPayload) error {
	return e.err
}

func TestServerMiddlewareChains(t *testing.T) {
	t.Run("basic chain execution", func(t *testing.T) {
		mw := middleware.New[testPayload, testKey](true)

		el1 := &testElement{key: "first"}
		el2 := &testElement{key: "second"}

		require.NoError(t, mw.Add(el1))
		require.NoError(t, mw.Add(el2))

		payload := testPayload{value: "test"}
		err := mw.PassThroughRequestChain(payload)
		assert.NoError(t, err)
		assert.True(t, el1.reqCalled)
		assert.True(t, el2.reqCalled)

		err = mw.PassThroughResponseChain(payload)
		assert.NoError(t, err)
		assert.True(t, el1.resCalled)
		assert.True(t, el2.resCalled)
	})

	t.Run("insert after", func(t *testing.T) {
		mw := middleware.New[testPayload, testKey](true)

		el1 := &testElement{key: "first"}
		el2 := &testElement{key: "second"}
		el3 := &testElement{key: "third"}

		require.NoError(t, mw.Add(el1))
		require.NoError(t, mw.Add(el2))
		require.NoError(t, mw.InsertAfter("first", el3))

		payload := testPayload{value: "test"}
		err := mw.PassThroughRequestChain(payload)
		assert.NoError(t, err)
		assert.True(t, el1.reqCalled)
		assert.True(t, el3.reqCalled)
		assert.True(t, el2.reqCalled)
	})

	t.Run("error propagation", func(t *testing.T) {
		mw := middleware.New[testPayload, testKey](true)

		testErr := errors.New("handler error")
		el1 := &testElement{key: "first"}
		errorEl := &errorElement{
			testElement: testElement{key: "error"},
			err:         testErr,
		}
		el2 := &testElement{key: "second"}

		require.NoError(t, mw.Add(el1))
		require.NoError(t, mw.Add(errorEl))
		require.NoError(t, mw.Add(el2))

		payload := testPayload{value: "test"}
		err := mw.PassThroughRequestChain(payload)
		assert.ErrorIs(t, err, testErr)
		assert.True(t, el1.reqCalled)
		assert.False(t, el2.reqCalled)
	})

	t.Run("join chains", func(t *testing.T) {
		mw1 := middleware.New[testPayload, testKey](true)
		mw2 := middleware.New[testPayload, testKey](true)

		el1 := &testElement{key: "first"}
		el2 := &testElement{key: "second"}

		require.NoError(t, mw1.Add(el1))
		require.NoError(t, mw2.Add(el2))

		combined, err := mw1.Join(mw2)
		require.NoError(t, err)
		payload := testPayload{value: "test"}
		err = combined.PassThroughRequestChain(payload)
		assert.NoError(t, err)
		assert.True(t, el1.reqCalled)
		assert.True(t, el2.reqCalled)
	})
}

func TestClientMiddlewareOrder(t *testing.T) {
	// Create client middleware (isServer = false)
	mw := middleware.New[testPayload, testKey](false)

	// Track execution order
	var execOrder []string
	recordOrder := func(id string) {
		execOrder = append(execOrder, id)
	}

	// Create test elements that record their execution order
	el1 := &testElement{
		key: "first",
		Callback: func(next cor.NextFn, payload testPayload) error {
			recordOrder("first")
			return next()
		},
	}
	el2 := &testElement{
		key: "second",
		Callback: func(next cor.NextFn, payload testPayload) error {
			recordOrder("second")
			return next()
		},
	}
	el3 := &testElement{
		key: "third",
		Callback: func(next cor.NextFn, payload testPayload) error {
			recordOrder("third")
			return next()
		},
	}

	// Add elements in order (should be reversed for request chain)
	require.NoError(t, mw.Add(el1))
	require.NoError(t, mw.Add(el2))
	require.NoError(t, mw.Add(el3))

	payload := testPayload{value: "test"}

	// Test request chain order (should be reversed)
	t.Run("client request chain reverse order", func(t *testing.T) {
		execOrder = nil // Reset
		err := mw.PassThroughRequestChain(payload)
		assert.NoError(t, err)
		assert.Equal(t, []string{"third", "second", "first"}, execOrder)

		// Verify response chain (normal order)
		execOrder = nil
		err = mw.PassThroughResponseChain(payload)
		assert.NoError(t, err)
		assert.Equal(t, []string{"first", "second", "third"}, execOrder)
	})
}
