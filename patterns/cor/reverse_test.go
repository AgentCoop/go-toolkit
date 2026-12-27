package cor_test

import (
	"errors"
	"testing"

	"go-toolkit/patterns/cor"

	"github.com/stretchr/testify/require"
)

func TestPassThroughReverse(t *testing.T) {
	for _, reverse := range []bool{false, true} {
		c := cor.New[*request, elementKey]()
		want, opposite := "abc", "cba"
		if reverse {
			c = cor.New[*request, elementKey](cor.Options{}.WithReverseOrder())
			want, opposite = opposite, want
		}
		require.NoError(t, c.InsertBefore(keyB, &element{key: keyA, val: "a"}))
		req := &request{}
		require.ErrorIs(t, c.PassThroughReverse(req), cor.ErrMissingHandler)
		require.Empty(t, req.str)
		require.NoError(t, c.Append(&element{key: keyB, val: "b"}))
		require.NoError(t, c.InsertAfter(keyB, &element{key: keyC, val: "c"}))

		require.NoError(t, c.PassThroughReverse(req))
		require.Equal(t, opposite, req.str)
		req = &request{}
		require.NoError(t, c.PassThrough(req))
		require.Equal(t, want, req.str)
	}
}

func TestPassThroughReverseContinuation(t *testing.T) {
	c := cor.New[*request, elementKey]()
	sentinel := errors.New("stop")
	require.NoError(t, c.PassThroughReverse(&request{}))
	require.NoError(t, c.Append(
		&element{key: keyA, val: "a"},
		&element{key: keyB, val: "b", err: sentinel},
		cor.FuncHandler[*request, elementKey]{ID: keyC, Handle: func(next cor.NextFn, r *request) error {
			r.str += "["
			err := next()
			if !errors.Is(err, sentinel) {
				return err
			}
			err = next()
			r.str += "]"
			return err
		}},
	))
	req := &request{}
	require.ErrorIs(t, c.PassThroughReverse(req), sentinel)
	require.Equal(t, "[bb]", req.str)
}

func TestPassThroughReverseMutation(t *testing.T) {
	c := cor.New[*request, elementKey]()
	require.NoError(t, c.Append(&element{key: keyA, val: "a"}))
	mutated := false
	require.NoError(t, c.Append(cor.FuncHandler[*request, elementKey]{
		ID: keyB,
		Handle: func(next cor.NextFn, r *request) error {
			r.str += "b"
			if !mutated {
				mutated = true
				if err := c.Append(&element{key: keyC, val: "c"}); err != nil {
					return err
				}
			}
			return next()
		},
	}))
	r := &request{}
	require.NoError(t, c.PassThroughReverse(r))
	require.Equal(t, "ba", r.str)
	r = &request{}
	require.NoError(t, c.PassThroughReverse(r))
	require.Equal(t, "cba", r.str)
}
