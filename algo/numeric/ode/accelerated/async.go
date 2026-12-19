package accelerated

import (
	"context"
	"errors"
	"math"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/algo/numeric/ode/internal/scheme"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// FSAL is valid only when the last stage is exactly the high order solution.
func fsalTable(t *scheme.Tableau) bool {
	last := len(t.C) - 1
	if last < 1 || t.C[0] != 0 || t.C[last] != 1 || t.B[last] != 0 || len(t.A[last]) != last {
		return false
	}
	for j, b := range t.A[last] {
		if b != t.B[j] {
			return false
		}
	}
	return true
}

func (w *workspace) initAsync(ctx context.Context, a *arena) error {
	var err error
	w.fsal = fsalTable(w.spec.Table)
	// The first predicate is sticky for all stage combinations; each RHS
	// writes a separate predicate so a later valid result cannot hide a failure.
	w.flags, err = allocVector[int64](ctx, a, len(w.k)+1)
	if err != nil {
		return err
	}
	w.flagSlots = make([]view.Vector[int64], w.flags.Len())
	w.flagValues = make([]int64, w.flags.Len())
	for i := range w.flagSlots {
		w.flagSlots[i], err = w.flags.Slice(i, i+1)
		if err != nil {
			return err
		}
	}
	w.stream, err = w.exec.NewStream(ctx)
	return err
}

func (w *workspace) checkedCombination(ctx context.Context, d vec, inputs []vec, weights, subtract []float64, h float64, y vec, base bool) error {
	var xs [vector.MaxCombinationTerms]vec
	var cs [vector.MaxCombinationTerms]float64
	n := 0
	for i, b := range weights {
		if subtract != nil {
			b -= subtract[i]
		}
		if b != 0 {
			if n == len(xs) {
				return vector.ErrCombinationTerms
			}
			xs[n], cs[n] = inputs[i], h*b
			n++
		}
	}
	if base {
		if n == len(xs) {
			return vector.ErrCombinationTerms
		}
		xs[n], cs[n] = y, 1
		n++
	}
	return w.ops.LinearCombinationCheckedAsync(ctx, w.stream, w.flagSlots[0], d, xs[:n], cs[:n])
}

func (w *workspace) explicitAsync(ctx context.Context, t, t1 float64, y, out vec, estimate bool) (err error) {
	// Rejected/cancelled trials must not leave work operating on owned storage.
	// Drain even on submission failure; cancellation prevents commit, not drain.
	drained := false
	defer func() {
		if !drained {
			if syncErr := w.stream.Synchronize(context.WithoutCancel(ctx)); syncErr != nil {
				// A broken stream is not a retryable numerical failure.
				err = &scheme.CallbackError{Kind: "stream", Err: errors.Join(err, syncErr)}
			}
		}
	}()
	for i := range w.flagValues {
		w.flagValues[i] = 1
	}
	if err = write(ctx, w.flags, w.flagValues); err != nil {
		return err
	}
	tab := w.spec.Table
	h := t1 - t
	for i, c := range tab.C {
		if err = ctx.Err(); err != nil {
			return err
		}
		if i == 0 && w.reuseFirst {
			continue
		}
		stage := w.stage
		if i == 0 {
			stage = y
		} else {
			if w.fsal && i == len(tab.C)-1 {
				stage = out
			}
			if err = w.checkedCombination(ctx, stage, w.k[:i], tab.A[i], nil, h, y, true); err != nil {
				return err
			}
		}
		ti := t + c*h
		if c == 1 {
			ti = t1
		}
		if !scheme.Finite(ti) {
			return ode.ErrNonFinite
		}
		if err = w.ops.FillAsync(ctx, w.stream, w.k[i], math.NaN()); err != nil {
			return err
		}
		w.stats.FunctionEvaluations++
		if err = w.p.AsyncRHS(ctx, w.stream, ti, stage, w.k[i]); err != nil {
			return &scheme.CallbackError{Kind: "RHS", Err: err}
		}
		if err = reduction.Float64().AllFiniteAsync(ctx, w.stream, w.flagSlots[i+1], w.k[i]); err != nil {
			return err
		}
	}
	if !w.fsal {
		if err = w.checkedCombination(ctx, out, w.k, tab.B, nil, h, y, true); err != nil {
			return err
		}
	}
	if estimate {
		// Estimate nonfiniteness is handled by the weighted error norm, just like
		// the synchronous implementation. It must not change the checked stage flag.
		var xs [vector.MaxCombinationTerms]vec
		var cs [vector.MaxCombinationTerms]float64
		n := 0
		for i, b := range tab.B {
			if b -= tab.Low[i]; b != 0 {
				if n == len(xs) {
					return vector.ErrCombinationTerms
				}
				xs[n], cs[n] = w.k[i], h*b
				n++
			}
		}
		if err = w.ops.LinearCombinationAsync(ctx, w.stream, w.estimate, xs[:n], cs[:n]); err != nil {
			return err
		}
	}
	err = w.stream.Synchronize(context.WithoutCancel(ctx))
	drained = true
	if err != nil {
		return err
	}
	if err = read(ctx, w.flags, w.flagValues); err != nil {
		return err
	}
	for _, v := range w.flagValues {
		if v != 1 {
			return ode.ErrNonFinite
		}
	}
	return ctx.Err()
}
