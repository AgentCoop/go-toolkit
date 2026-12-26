package model

import (
	"context"
	"errors"
	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/learning"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// ErrStaleCache indicates the cached keys/values predate a parameter update.
var ErrStaleCache = errors.New("nn/model: stale KV cache; reset required")

// KVCache owns resident, per-layer key/value storage for ONE causal sequence.
// A parameter revision invalidates nonempty caches; Reset before reuse. The caller owns the cache and must
// close it before closing the execution; it is not concurrency-safe.
type KVCache struct {
	owner    *Transformer
	w        *resident.Workspace
	tape     *ad.Tape
	k, v     []view.Vector[float64]
	used     int
	revision uint64
	closed   bool
}

func (m *Transformer) NewKVCache(ctx context.Context) (c *KVCache, err error) {
	if m.Execution() == nil {
		return nil, compute.ErrClosed
	}
	if !m.o.Causal {
		return nil, learning.ErrInvalidOption
	}
	w, err := resident.New(ctx, m.Execution())
	if err != nil {
		return nil, err
	}
	c = &KVCache{owner: m, w: w}
	defer func() {
		if err != nil {
			err = errors.Join(err, c.Close())
			c = nil
		}
	}()
	c.tape, err = ad.New(ctx, m.Execution())
	if err != nil {
		return c, err
	}
	for range m.blocks {
		k, e := resident.Alloc[float64](ctx, w, m.o.MaxTokens*m.o.Features)
		if e != nil {
			return c, e
		}
		v, e := resident.Alloc[float64](ctx, w, m.o.MaxTokens*m.o.Features)
		if e != nil {
			return c, e
		}
		c.k = append(c.k, k)
		c.v = append(c.v, v)
	}
	return c, nil
}
func (c *KVCache) Len() int {
	if c == nil || c.closed {
		return 0
	}
	return c.used
}
func (c *KVCache) Reset() error {
	if c == nil || c.closed {
		return compute.ErrClosed
	}
	c.used = 0
	return nil
}
func (c *KVCache) Close() error {
	if c == nil || c.closed {
		return nil
	}
	c.closed = true
	var err error
	if c.tape != nil {
		err = c.tape.Close()
	}
	return errors.Join(err, c.w.Close())
}

// Decode appends a nonempty chunk and returns logits only for the new tokens.
// Length advances only after every cache write completes.
func (m *Transformer) Decode(ctx context.Context, c *KVCache, ids []int) ([]float64, error) {
	if c == nil || c.closed || m.Execution() == nil {
		return nil, compute.ErrClosed
	}
	if c.owner != m {
		return nil, learning.ErrInvalidOption
	}
	if c.used > 0 && c.revision != m.params.Revision() {
		return nil, ErrStaleCache
	}
	if e := m.validate(ids, 1, len(ids), c.used); e != nil {
		return nil, e
	}
	t := c.tape
	if e := t.Reset(ctx); e != nil {
		return nil, e
	}
	f := m.o.Features
	var pk, pv []ad.Tensor
	if c.used > 0 {
		for i := range m.blocks {
			k, e := c.k[i].Slice(0, c.used*f)
			if e != nil {
				return nil, e
			}
			v, e := c.v[i].Slice(0, c.used*f)
			if e != nil {
				return nil, e
			}
			a, e := t.Borrow(ctx, c.used, f, k, false)
			if e != nil {
				return nil, e
			}
			b, e := t.Borrow(ctx, c.used, f, v, false)
			if e != nil {
				return nil, e
			}
			pk = append(pk, a)
			pv = append(pv, b)
		}
	}
	flat, e := m.params.Flat()
	if e != nil {
		return nil, e
	}
	pass, ks, vs, e := forwardTokens(ctx, m, t, flat, ids, 1, len(ids), false, false, c.used, pk, pv)
	if e != nil {
		return nil, e
	}
	result, e := t.Values(ctx, pass.Output)
	if e != nil {
		return nil, e
	}
	for i := range m.blocks {
		for j, src := range []ad.Tensor{ks[i], vs[i]} {
			dest := c.k[i]
			if j == 1 {
				dest = c.v[i]
			}
			d, e := dest.Slice(c.used*f, (c.used+len(ids))*f)
			if e != nil {
				return nil, e
			}
			s, e := t.Value(ctx, src)
			if e != nil {
				return nil, e
			}
			if e = vector.Float64().Copy(ctx, m.Execution(), d, s); e != nil {
				return nil, e
			}
		}
	}
	c.revision = m.params.Revision()
	c.used += len(ids)
	return result, nil
}
