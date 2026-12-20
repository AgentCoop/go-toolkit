package accelerated

import (
	"context"
	"math"

	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/numeric/differentiation/autodiff"
)

// AddScalar adds a constant to all elements without broadcasting storage.
func (t *Tape) AddScalar(ctx context.Context, x Tensor, value float64) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return Tensor{}, autodiff.ErrNonFinite
	}
	r, err := t.allocate(ctx, a.rows, a.cols, a.active, addScalar)
	if err != nil {
		return Tensor{}, err
	}
	ones, err := t.oneVector(ctx, a.value.Len())
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	if err = vo.CopyAsync(ctx, t.stream, r.value, a.value); err != nil {
		return Tensor{}, t.fail(err)
	}
	if err = vo.AXPYAsync(ctx, t.stream, r.value, ones, value); err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}

// LogSoftmaxRows normalizes each row independently using max-shifted
// log-sum-exp. All scalars remain resident; no host numerical readback.
// This reference implementation composes existing row reduction kernels.
func (t *Tape) LogSoftmaxRows(ctx context.Context, x Tensor) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	r, err := t.allocate(ctx, a.rows, a.cols, a.active, logSoftmax)
	if err != nil {
		return Tensor{}, err
	}
	s := t.stream
	ones, err := t.oneVector(ctx, a.cols)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	scalar, err := t.temp(ctx, 1, 2)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	idx, err := resident.Alloc[int64](ctx, t.w, 1)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	if err = vo.CopyAsync(ctx, s, r.value, a.value); err != nil {
		return Tensor{}, t.fail(err)
	}
	for i := 0; i < a.rows; i++ {
		row, err := r.value.Slice(i*a.cols, (i+1)*a.cols)
		if err != nil {
			return Tensor{}, t.fail(err)
		}
		if err = ro.MaxAsync(ctx, s, scalar, idx, row); err != nil {
			return Tensor{}, t.fail(err)
		}
		if err = vo.ScaleAsync(ctx, s, scalar, -1); err != nil {
			return Tensor{}, t.fail(err)
		}
		if err = vo.AXPYByScalarAsync(ctx, s, row, ones, scalar); err != nil {
			return Tensor{}, t.fail(err)
		}
		if err = ro.LogSumExpAsync(ctx, s, scalar, row); err != nil {
			return Tensor{}, t.fail(err)
		}
		if err = vo.ScaleAsync(ctx, s, scalar, -1); err != nil {
			return Tensor{}, t.fail(err)
		}
		if err = vo.AXPYByScalarAsync(ctx, s, row, ones, scalar); err != nil {
			return Tensor{}, t.fail(err)
		}
	}
	return t.makeRecord(ctx, r, x)
}
func (t *Tape) SoftmaxRows(ctx context.Context, x Tensor) (Tensor, error) {
	z, err := t.LogSoftmaxRows(ctx, x)
	if err != nil {
		return Tensor{}, err
	}
	return t.Exp(ctx, z)
}

// dX = G - exp(logsoftmax(X))*sum(G, row).
func (t *Tape) logSoftmaxBack(ctx context.Context, r, a *record) error {
	s := t.stream
	if err := vo.AXPYAsync(ctx, s, a.grad, r.grad, 1); err != nil {
		return err
	}
	prob, err := t.temp(ctx, r.value.Len(), 0)
	if err != nil {
		return err
	}
	scalar, err := t.temp(ctx, 1, 2)
	if err != nil {
		return err
	}
	if err = eo.ExpAsync(ctx, s, prob, r.value); err != nil {
		return err
	}
	for i := 0; i < r.rows; i++ {
		lo, hi := i*r.cols, (i+1)*r.cols
		g, err := r.grad.Slice(lo, hi)
		if err != nil {
			return err
		}
		d, err := a.grad.Slice(lo, hi)
		if err != nil {
			return err
		}
		p, err := prob.Slice(lo, hi)
		if err != nil {
			return err
		}
		if err = ro.SumAsync(ctx, s, scalar, g); err != nil {
			return err
		}
		if err = vo.ScaleAsync(ctx, s, scalar, -1); err != nil {
			return err
		}
		if err = vo.AXPYByScalarAsync(ctx, s, d, p, scalar); err != nil {
			return err
		}
	}
	return nil
}
