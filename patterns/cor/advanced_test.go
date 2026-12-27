package cor_test

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"
	"time"

	"go-toolkit/patterns/cor"

	"github.com/stretchr/testify/require"
)

func TestZeroValueAndKeys(t *testing.T) {
	var c cor.Chain[*request, elementKey]
	require.Zero(t, c.Length())
	require.NoError(t, c.Validate())
	keys, err := c.Keys()
	require.NoError(t, err)
	require.Empty(t, keys)
	require.NoError(t, c.PassThrough(&request{}))

	require.NoError(t, c.Append(&element{key: keyA}, &element{key: keyB}))
	keys, err = c.Keys()
	require.NoError(t, err)
	require.Equal(t, []elementKey{keyA, keyB}, keys)
	keys[0] = keyC
	again, err := c.Keys()
	require.NoError(t, err)
	require.Equal(t, []elementKey{keyA, keyB}, again)
}

func TestAppendAtomicAndNil(t *testing.T) {
	c := cor.New[*request, elementKey]()
	require.NoError(t, c.Append(&element{key: keyA, val: "a"}))
	require.NoError(t, c.Validate()) // Populate the execution cache.
	require.ErrorIs(t, c.Append(&element{key: keyB}, &element{key: keyA}), cor.ErrDuplicateKey)
	require.ErrorIs(t, c.Append(&element{key: keyB}, &element{key: keyB}), cor.ErrDuplicateKey)
	require.Equal(t, 1, c.Length())
	var nilElement *element
	require.NoError(t, c.Append(nil, nilElement))
	require.ErrorIs(t, c.InsertBefore(keyA, nil), cor.ErrNilHandler)
	require.ErrorIs(t, c.InsertAfter(keyA, nilElement), cor.ErrNilHandler)
	require.ErrorIs(t, c.Append(cor.FuncHandler[*request, elementKey]{ID: keyC}), cor.ErrNilHandler)
	require.ErrorIs(t, c.InsertAfter(keyA, &cor.FuncHandler[*request, elementKey]{ID: keyC}), cor.ErrNilHandler)
	require.ErrorIs(t, c.InsertAfter(keyB, &element{key: keyA}), cor.ErrDuplicateKey)
	require.Equal(t, 1, c.Length())
	req := &request{}
	require.NoError(t, c.PassThrough(req))
	require.Equal(t, "a", req.str)
}

func TestInvalidKeys(t *testing.T) {
	c := cor.New[int, any]()
	callback := func(next cor.NextFn, _ int) error { return next() }
	for _, key := range []any{[]int{1}, map[string]int{}, math.NaN(), struct{ X any }{[]int{}}} {
		h := cor.FuncHandler[int, any]{ID: key, Handle: callback}
		require.ErrorIs(t, c.Append(h), cor.ErrInvalidKey)
		require.ErrorIs(t, c.InsertBefore(key, cor.FuncHandler[int, any]{ID: "valid", Handle: callback}), cor.ErrInvalidKey)
	}
	require.Zero(t, c.Length())
	require.NoError(t, c.Append(cor.FuncHandler[int, any]{ID: nil, Handle: callback}))
	require.NoError(t, c.PassThrough(1))
	keys, err := c.Keys()
	require.NoError(t, err)
	require.Equal(t, []any{nil}, keys)
}

func TestForwardReferenceBeforeAndReverse(t *testing.T) {
	c := cor.New[*request, elementKey](cor.Options{}.WithReverseOrder())
	require.NoError(t, c.InsertBefore(keyB, &element{key: keyA, val: "a"}))
	require.ErrorIs(t, c.Validate(), cor.ErrMissingHandler)
	_, err := c.Keys()
	require.ErrorIs(t, err, cor.ErrMissingHandler)
	require.NoError(t, c.Append(&element{key: keyB, val: "b"}))
	require.NoError(t, c.Validate())
	keys, err := c.Keys()
	require.NoError(t, err)
	require.Equal(t, []elementKey{keyB, keyA}, keys)
	req := &request{}
	require.NoError(t, c.PassThrough(req))
	require.Equal(t, "ba", req.str)
}

func TestMiddlewareUnwindingAndRetry(t *testing.T) {
	c := cor.New[*request, elementKey]()
	sentinel := errors.New("downstream error")
	require.NoError(t, c.Append(
		cor.FuncHandler[*request, elementKey]{ID: keyA, Handle: func(next cor.NextFn, r *request) error {
			r.str += "["
			err := next()
			if !errors.Is(err, sentinel) {
				return fmt.Errorf("unexpected downstream result: %v", err)
			}
			err = next() // Retry the remainder of this same execution.
			r.str += "]"
			return err
		}},
		cor.FuncHandler[*request, elementKey]{ID: keyB, Handle: func(next cor.NextFn, r *request) error {
			r.str += "("
			err := next()
			r.str += ")"
			return err
		}},
		&element{key: keyC, val: "c", err: sentinel},
	))
	req := &request{}
	require.ErrorIs(t, c.PassThrough(req), sentinel)
	require.Equal(t, "[(c)(c)]", req.str)
}

func TestCloneAndJoinIsolation(t *testing.T) {
	a := cor.New[*request, elementKey](cor.Options{}.WithReverseOrder())
	b := cor.New[*request, elementKey]()
	require.NoError(t, a.InsertBefore(keyB, &element{key: keyA, val: "a"}))
	require.NoError(t, b.Append(&element{key: keyB, val: "b"}))
	clone := a.Clone()
	require.NoError(t, clone.Append(&element{key: keyB, val: "b"}))
	require.ErrorIs(t, a.Validate(), cor.ErrMissingHandler)

	joined, err := a.Join(nil, b)
	require.NoError(t, err)
	keys, err := joined.Keys()
	require.NoError(t, err)
	require.Equal(t, []elementKey{keyB, keyA}, keys)
	require.NoError(t, a.Append(&element{key: keyC, val: "c"}))
	require.NoError(t, b.Append(&element{key: keyD, val: "d"}))
	require.NoError(t, joined.Append(&element{key: keyE, val: "e"}))
	require.Equal(t, 2, a.Length())
	require.Equal(t, 2, b.Length())
	require.Equal(t, 2, clone.Length())
	require.Equal(t, 3, joined.Length())
	req := &request{}
	require.NoError(t, clone.PassThrough(req))
	require.Equal(t, "ba", req.str)
}

func TestJoinConflicts(t *testing.T) {
	a := cor.New[*request, elementKey]()
	b := cor.New[*request, elementKey]()
	require.NoError(t, a.Append(&element{key: keyA}))
	require.NoError(t, b.Append(&element{key: keyA}))
	joined, err := a.Join(b)
	require.ErrorIs(t, err, cor.ErrDuplicateKey)
	require.Nil(t, joined)
	require.Equal(t, 1, a.Length())
	require.Equal(t, 1, b.Length())
	joined, err = a.Join(a)
	require.ErrorIs(t, err, cor.ErrDuplicateKey)
	require.Nil(t, joined)

	left := cor.New[*request, elementKey]()
	right := cor.New[*request, elementKey]()
	require.NoError(t, left.InsertBefore(keyB, &element{key: keyA}))
	require.NoError(t, right.InsertBefore(keyA, &element{key: keyB}))
	joined, err = left.Join(right)
	require.ErrorIs(t, err, cor.ErrCycleDetected)
	require.Nil(t, joined)
	require.ErrorIs(t, left.Validate(), cor.ErrMissingHandler)
	require.ErrorIs(t, right.Validate(), cor.ErrMissingHandler)
}

func TestExecutionSnapshot(t *testing.T) {
	c := cor.New[*request, elementKey]()
	entered, proceed := make(chan struct{}), make(chan struct{})
	released := false
	defer func() {
		if !released {
			close(proceed)
		}
	}()
	var once sync.Once
	require.NoError(t, c.Append(cor.FuncHandler[*request, elementKey]{ID: keyA, Handle: func(next cor.NextFn, r *request) error {
		r.str += "a"
		once.Do(func() { close(entered); <-proceed })
		return next()
	}}))
	req := &request{}
	done := make(chan error, 1)
	go func() { done <- c.PassThrough(req) }()
	select {
	case <-entered:
	case <-time.After(5 * time.Second):
		t.Fatal("handler did not start")
	}
	require.NoError(t, c.Append(&element{key: keyB, val: "b"}))
	close(proceed)
	released = true
	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("execution did not complete")
	}
	require.Equal(t, "a", req.str)
	req = &request{}
	require.NoError(t, c.PassThrough(req))
	require.Equal(t, "ab", req.str)
}

func TestConcurrentReadWriteAndJoin(t *testing.T) {
	c := cor.New[int, int]()
	other := cor.New[int, int]()
	handler := func(key int) cor.FuncHandler[int, int] {
		return cor.FuncHandler[int, int]{ID: key, Handle: func(next cor.NextFn, _ int) error { return next() }}
	}
	require.NoError(t, other.Append(handler(-1)))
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
				if err := c.Append(handler(worker*50 + i)); err != nil {
					return err
				}
			}
			return nil
		})
	}
	for reader := 0; reader < 3; reader++ {
		run(func() error {
			for i := 0; i < 50; i++ {
				_ = c.Length()
				keys, err := c.Keys()
				if err != nil {
					return err
				}
				slices.Sort(keys)
				for j := 1; j < len(keys); j++ {
					if keys[j] == keys[j-1] {
						return errors.New("duplicate key in snapshot")
					}
				}
				if err := c.PassThrough(i); err != nil {
					return err
				}
				joined, err := c.Join(other)
				if err != nil {
					return err
				}
				if err := joined.Validate(); err != nil {
					return err
				}
			}
			return nil
		})
	}
	run(func() error {
		for i := 0; i < 50; i++ {
			joined, err := other.Join(c)
			if err != nil {
				return err
			}
			if err := joined.PassThrough(i); err != nil {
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
	require.Equal(t, 100, c.Length())
}

func TestDeterministicDependencyOrder(t *testing.T) {
	c := cor.New[*request, elementKey]()
	require.NoError(t, c.Append(&element{key: keyA}, &element{key: keyB}))
	require.NoError(t, c.InsertAfter(keyA, &element{key: keyC}))
	require.NoError(t, c.InsertAfter(keyA, &element{key: keyD}))
	require.NoError(t, c.InsertBefore(keyB, &element{key: keyE}))
	// A and E are initially ready. C and D become ready after A, then
	// B becomes ready after E, so FIFO topological order is A,E,C,D,B.
	want := []elementKey{keyA, keyE, keyC, keyD, keyB}
	for i := 0; i < 20; i++ {
		keys, err := c.Clone().Keys()
		require.NoError(t, err)
		require.Equal(t, want, keys)
	}
}

func BenchmarkPassThrough(b *testing.B) {
	for _, n := range []int{0, 1, 8, 64} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			c := cor.New[int, int]()
			for i := 0; i < n; i++ {
				require.NoError(b, c.Append(cor.FuncHandler[int, int]{ID: i, Handle: func(next cor.NextFn, _ int) error { return next() }}))
			}
			require.NoError(b, c.Validate())
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := c.PassThrough(i); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
