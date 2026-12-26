package attention

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/layer/position"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"math"
)

// ConcatRows concatenates matrices without breaking their gradient paths.
func ConcatRows[T ad.Real](ctx context.Context, t *ad.TapeOf[T], a, b ad.Tensor) (ad.Tensor, error) {
	if a.Cols() != b.Cols() {
		return ad.Tensor{}, learning.ErrDimension
	}
	x, e := t.Reshape(ctx, a, 1, a.Rows()*a.Cols())
	if e != nil {
		return ad.Tensor{}, e
	}
	y, e := t.Reshape(ctx, b, 1, b.Rows()*b.Cols())
	if e != nil {
		return ad.Tensor{}, e
	}
	z, e := t.ConcatCols(ctx, x, y)
	if e != nil {
		return ad.Tensor{}, e
	}
	return t.Reshape(ctx, z, a.Rows()+b.Rows(), a.Cols())
}

// DotProduct supports rectangular attention and exact causal prefixes after past
// cached tokens. Causal queries must correspond to the final q.Rows() keys.
func DotProduct[T ad.Real](ctx context.Context, t *ad.TapeOf[T], q, k, v ad.Tensor, causal bool, past int) (ad.Tensor, error) {
	for _, x := range []ad.Tensor{q, k, v} {
		if e := t.Validate(ctx, x); e != nil {
			return ad.Tensor{}, e
		}
	}
	if q.Cols() != k.Cols() || k.Rows() != v.Rows() || past < 0 || causal && (past > k.Rows() || q.Rows() != k.Rows()-past) {
		return ad.Tensor{}, learning.ErrDimension
	}
	attend := func(q, k, v ad.Tensor) (ad.Tensor, error) {
		kt, e := t.Transpose(ctx, k)
		if e != nil {
			return ad.Tensor{}, e
		}
		a, e := t.MatMul(ctx, q, kt)
		if e != nil {
			return ad.Tensor{}, e
		}
		a, e = t.Scale(ctx, a, 1/math.Sqrt(float64(q.Cols())))
		if e != nil {
			return ad.Tensor{}, e
		}
		a, e = t.SoftmaxRows(ctx, a)
		if e != nil {
			return ad.Tensor{}, e
		}
		return t.MatMul(ctx, a, v)
	}
	if !causal {
		return attend(q, k, v)
	}
	var out ad.Tensor
	for i := 0; i < q.Rows(); i++ {
		a, e := t.SliceFlat(ctx, q, i*q.Cols(), 1, q.Cols())
		if e != nil {
			return ad.Tensor{}, e
		}
		b, e := t.SliceFlat(ctx, k, 0, past+i+1, k.Cols())
		if e != nil {
			return ad.Tensor{}, e
		}
		c, e := t.SliceFlat(ctx, v, 0, past+i+1, v.Cols())
		if e != nil {
			return ad.Tensor{}, e
		}
		z, e := attend(a, b, c)
		if e != nil {
			return ad.Tensor{}, e
		}
		if i == 0 {
			out = z
		} else {
			out, e = ConcatRows(ctx, t, out, z)
			if e != nil {
				return ad.Tensor{}, e
			}
		}
	}
	return out, nil
}

// Rows computes multi-head self-attention for a single token sequence. A past
// key and value pair may be supplied for causal decoding. Returned keys/values
// contain only new tokens and are suitable for appending to the cache.
func Rows[T ad.Real](ctx context.Context, t *ad.TapeOf[T], x ad.Tensor, p []ad.Tensor, o Options, rotary bool, base float64, offset int, pastK, pastV *ad.Tensor) (out, key, value ad.Tensor, err error) {
	f := o.Features
	o.Tokens = x.Rows()
	if x.Cols() != f || (pastK == nil) != (pastV == nil) || offset < 0 {
		return out, key, value, learning.ErrDimension
	}
	_, specs, e := New(o).Plan(x.Rows() * f)
	if e != nil {
		return out, key, value, e
	}
	if len(p) != len(specs) {
		return out, key, value, learning.ErrDimension
	}
	for i, s := range specs {
		if p[i].Rows() != s.Rows || p[i].Cols() != s.Cols {
			return out, key, value, learning.ErrDimension
		}
	}
	z, e := t.MatMul(ctx, x, p[0])
	if e != nil {
		return out, key, value, e
	}
	if !o.NoBias {
		z, e = t.AddBias(ctx, z, p[2])
		if e != nil {
			return out, key, value, e
		}
	}
	q, e := t.SliceCols(ctx, z, 0, f)
	if e != nil {
		return out, key, value, e
	}
	key, e = t.SliceCols(ctx, z, f, 2*f)
	if e != nil {
		return out, key, value, e
	}
	value, e = t.SliceCols(ctx, z, 2*f, 3*f)
	if e != nil {
		return out, key, value, e
	}
	if rotary {
		q, e = position.Rotate(ctx, t, q, o.Heads, offset, base)
		if e != nil {
			return out, key, value, e
		}
		key, e = position.Rotate(ctx, t, key, o.Heads, offset, base)
		if e != nil {
			return out, key, value, e
		}
	}
	k, v := key, value
	past := 0
	if pastK != nil {
		past = pastK.Rows()
		if !o.Causal || past != offset || pastV.Rows() != past || pastK.Cols() != f || pastV.Cols() != f {
			return out, key, value, learning.ErrDimension
		}
		k, e = ConcatRows(ctx, t, *pastK, key)
		if e != nil {
			return out, key, value, e
		}
		v, e = ConcatRows(ctx, t, *pastV, value)
		if e != nil {
			return out, key, value, e
		}
	}
	d := f / o.Heads
	for h := 0; h < o.Heads; h++ {
		a, e := t.SliceCols(ctx, q, h*d, (h+1)*d)
		if e != nil {
			return out, key, value, e
		}
		b, e := t.SliceCols(ctx, k, h*d, (h+1)*d)
		if e != nil {
			return out, key, value, e
		}
		c, e := t.SliceCols(ctx, v, h*d, (h+1)*d)
		if e != nil {
			return out, key, value, e
		}
		y, e := DotProduct(ctx, t, a, b, c, o.Causal, past)
		if e != nil {
			return out, key, value, e
		}
		if h == 0 {
			out = y
		} else {
			out, e = t.ConcatCols(ctx, out, y)
			if e != nil {
				return out, key, value, e
			}
		}
	}
	out, e = t.MatMul(ctx, out, p[1])
	if e != nil {
		return out, key, value, e
	}
	if !o.NoBias {
		out, e = t.AddBias(ctx, out, p[3])
	}
	return out, key, value, e
}
