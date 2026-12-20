package accelerated

import (
	"context"

	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/algo/numeric/differentiation/autodiff/rule"
	dag "go-toolkit/algo/numeric/differentiation/autodiff/tape"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/view"
)

// Backward differentiates a scalar output with upstream seed one.
func (t *TapeOf[T]) Backward(ctx context.Context, output Tensor) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	r, err := t.get(output)
	if err != nil {
		return err
	}
	if r.value.Len() != 1 {
		return autodiff.ErrDimension
	}
	return t.backward(ctx, output, view.Vector[T]{}, true)
}

// VJP differentiates a matrix/vector output with the supplied resident
// upstream gradient, in row-major order. The seed is snapshotted on stream
// before clearing adjoints, so a previous gradient may be used as seed.
func (t *TapeOf[T]) VJP(ctx context.Context, output Tensor, seed view.Vector[T]) error {
	if err := t.check(ctx); err != nil {
		return err
	}
	r, err := t.get(output)
	if err != nil {
		return err
	}
	if err = seed.ValidateFor(t.w.Exec); err != nil {
		return err
	}
	if seed.Len() != r.value.Len() {
		return autodiff.ErrDimension
	}
	return t.backward(ctx, output, seed, false)
}

func (t *TapeOf[T]) backward(ctx context.Context, output Tensor, seed view.Vector[T], unit bool) error {
	order, err := t.graph.Reverse(output.id)
	if err != nil {
		return err
	}
	t.ready = false
	for _, r := range t.gradients {
		r.gradValid = false
	}
	t.gradients = t.gradients[:0]
	if !unit {
		v, err := t.temp(ctx, seed.Len(), 1)
		if err != nil {
			return t.fail(err)
		}
		if err = t.vo.CopyAsync(ctx, t.stream, v, seed); err != nil {
			return t.fail(err)
		}
		seed = v
	}
	for _, id := range order {
		r, _ := t.graph.Value(id)
		if !r.active {
			continue
		}
		if !r.grad.Valid() {
			r.grad, err = t.allocateValue(ctx, r.value.Len())
			if err != nil {
				return t.fail(err)
			}
		}
		if err = t.vo.FillAsync(ctx, t.stream, r.grad, 0); err != nil {
			return t.fail(err)
		}
		t.gradients = append(t.gradients, r)
	}
	out, _ := t.get(output)
	if out.active {
		if unit {
			err = t.vo.FillAsync(ctx, t.stream, out.grad, 1)
		} else {
			err = t.vo.CopyAsync(ctx, t.stream, out.grad, seed)
		}
		if err != nil {
			return t.fail(err)
		}
	}
	for _, id := range order {
		if err = ctx.Err(); err != nil {
			return t.fail(err)
		}
		r, _ := t.graph.Value(id)
		if !r.active || r.op == leaf {
			continue
		}
		parents, _ := t.graph.Parents(id)
		a, _ := t.graph.Value(parents[0])
		var b *record[T]
		if len(parents) > 1 {
			b, _ = t.graph.Value(parents[1])
		}
		if err = t.propagate(ctx, r, a, b); err != nil {
			return t.fail(err)
		}
	}
	if err = t.validateFinite(ctx, order, seed, unit); err != nil {
		return t.fail(err)
	}
	if err = t.CommitState(ctx); err != nil {
		return t.fail(err)
	}
	for _, r := range t.gradients {
		r.gradValid = true
	}
	t.ready = true
	return nil
}

// Validate each relevant primal and active adjoint with resident reductions,
// then read one compact vector of status flags after one synchronization.
func (t *TapeOf[T]) validateFinite(ctx context.Context, order []dag.ID, seed view.Vector[T], unit bool) error {
	n := len(order) + len(t.gradients)
	if !unit {
		n++
	}
	if t.flags.Len() < n {
		flags, err := resident.Alloc[int64](ctx, t.w, n)
		if err != nil {
			return err
		}
		t.flags = flags
	}
	flags, err := t.flags.Slice(0, n)
	if err != nil {
		return err
	}
	i := 0
	check := func(v view.Vector[T]) error {
		d, err := flags.Slice(i, i+1)
		if err != nil {
			return err
		}
		i++
		return t.ro.AllFiniteAsync(ctx, t.stream, d, v)
	}
	if !unit {
		if err = check(seed); err != nil {
			return err
		}
	}
	for _, id := range order {
		r, _ := t.graph.Value(id)
		if err = check(r.value); err != nil {
			return err
		}
	}
	for _, r := range t.gradients {
		if err = check(r.grad); err != nil {
			return err
		}
	}
	if err = t.stream.Synchronize(ctx); err != nil {
		return err
	}
	result, err := resident.Download(ctx, t.w, flags)
	if err != nil {
		return err
	}
	for _, v := range result {
		if v != 1 {
			return autodiff.ErrNonFinite
		}
	}
	return nil
}

func (t *TapeOf[T]) propagate(ctx context.Context, r, a, b *record[T]) error {
	s, g := t.stream, r.grad
	add := func(dst *record[T], src view.Vector[T], factor float64) error {
		if !dst.active {
			return nil
		}
		return t.vo.AXPYAsync(ctx, s, dst.grad, src, T(factor))
	}
	switch r.op {
	case unary:
		if !a.active {
			return nil
		}
		return t.unaryBack(ctx, r, a)
	case binary:
		switch r.b {
		case rule.Add, rule.Sub:
			if err := add(a, g, 1); err != nil {
				return err
			}
			f := 1.0
			if r.b == rule.Sub {
				f = -1
			}
			return add(b, g, f)
		case rule.Mul:
			temp, err := t.temp(ctx, g.Len(), 0)
			if err != nil {
				return err
			}
			if a.active {
				if err = t.eo.MulAsync(ctx, s, temp, g, b.value); err != nil {
					return err
				}
				if err = add(a, temp, 1); err != nil {
					return err
				}
			}
			if b.active {
				if err = t.eo.MulAsync(ctx, s, temp, g, a.value); err != nil {
					return err
				}
				return add(b, temp, 1)
			}
		case rule.Div:
			temp, err := t.temp(ctx, g.Len(), 0)
			if err != nil {
				return err
			}
			if a.active {
				if err = t.eo.DivAsync(ctx, s, temp, g, b.value); err != nil {
					return err
				}
				if err = add(a, temp, 1); err != nil {
					return err
				}
			}
			if b.active {
				if err = t.eo.MulAsync(ctx, s, temp, g, r.value); err != nil {
					return err
				}
				if err = t.eo.DivAsync(ctx, s, temp, temp, b.value); err != nil {
					return err
				}
				return add(b, temp, -1)
			}
		}
	case addScalar:
		return add(a, g, 1)
	case logSoftmax, reshape, sliceFlat, remap, concatCols, rowReduce, broadcastRow:
		return t.tensorBack(ctx, r, a, b)
	case scale:
		return add(a, g, r.p)
	case sum, mean:
		if !a.active {
			return nil
		}
		temp, err := t.temp(ctx, a.value.Len(), 0)
		if err != nil {
			return err
		}
		f := 1.0
		if r.op == mean {
			f /= float64(a.value.Len())
		}
		if err = t.vo.FillAsync(ctx, s, temp, T(f)); err != nil {
			return err
		}
		if err = t.vo.ScaleByScalarAsync(ctx, s, temp, g); err != nil {
			return err
		}
		return add(a, temp, 1)
	case batchMatMul:
		return t.batchBack(ctx, r, a, b)
	case matmul:
		gm := matrix(g, r.rows, r.cols)
		if a.active {
			err := t.lo.GEMMExAsync(ctx, s, matrix(a.grad, a.rows, a.cols), gm, matrix(b.value, b.rows, b.cols), 1, 1, linalg.GEMMOptions{TransB: linalg.Trans})
			if err != nil {
				return err
			}
		}
		if b.active {
			return t.lo.GEMMExAsync(ctx, s, matrix(b.grad, b.rows, b.cols), matrix(a.value, a.rows, a.cols), gm, 1, 1, linalg.GEMMOptions{TransA: linalg.Trans})
		}
	case transpose:
		if !a.active {
			return nil
		}
		temp, err := t.temp(ctx, a.value.Len(), 0)
		if err != nil {
			return err
		}
		if err = t.lo.TransposeCopyAsync(ctx, s, matrix(temp, a.rows, a.cols), matrix(g, r.rows, r.cols)); err != nil {
			return err
		}
		return add(a, temp, 1)
	case addBias:
		if err := add(a, g, 1); err != nil {
			return err
		}
		if b.active {
			ones, err := t.oneVector(ctx, a.rows)
			if err != nil {
				return err
			}
			return t.lo.GEMMAsync(ctx, s, matrix(b.grad, 1, b.cols), matrix(ones, 1, a.rows), matrix(g, r.rows, r.cols), 1, 1)
		}
	case sumRows:
		if !a.active {
			return nil
		}
		ones, err := t.oneVector(ctx, a.rows)
		if err != nil {
			return err
		}
		return t.lo.GEMMAsync(ctx, s, matrix(a.grad, a.rows, a.cols), matrix(ones, a.rows, 1), matrix(g, 1, r.cols), 1, 1)
	}
	return nil
}

func (t *TapeOf[T]) unaryBack(ctx context.Context, r, a *record[T]) error {
	s, g := t.stream, r.grad
	if r.u == rule.Neg {
		return t.vo.AXPYAsync(ctx, s, a.grad, g, -1)
	}
	if r.u == rule.Pow && r.p == 0 {
		return nil
	}
	if r.u == rule.Pow && r.p == 1 {
		return t.vo.AXPYAsync(ctx, s, a.grad, g, 1)
	}
	temp, err := t.temp(ctx, g.Len(), 0)
	if err != nil {
		return err
	}
	factor := 1.0
	switch r.u {
	case rule.Square:
		factor = 2
		err = t.eo.MulAsync(ctx, s, temp, g, a.value)
	case rule.Exp:
		err = t.eo.MulAsync(ctx, s, temp, g, r.value)
	case rule.Log:
		err = t.eo.DivAsync(ctx, s, temp, g, a.value)
	case rule.Sqrt:
		factor = .5
		err = t.eo.DivAsync(ctx, s, temp, g, r.value)
	case rule.Sin:
		if err = t.eo.CosAsync(ctx, s, temp, a.value); err == nil {
			err = t.eo.MulAsync(ctx, s, temp, temp, g)
		}
	case rule.Cos:
		factor = -1
		if err = t.eo.SinAsync(ctx, s, temp, a.value); err == nil {
			err = t.eo.MulAsync(ctx, s, temp, temp, g)
		}
	case rule.Tanh:
		ones, e := t.oneVector(ctx, g.Len())
		if e != nil {
			return e
		}
		if err = t.eo.SquareAsync(ctx, s, temp, r.value); err == nil {
			err = t.eo.SubAsync(ctx, s, temp, ones, temp)
		}
		if err == nil {
			err = t.eo.MulAsync(ctx, s, temp, temp, g)
		}
	case rule.Sigmoid:
		ones, e := t.oneVector(ctx, g.Len())
		if e != nil {
			return e
		}
		if err = t.eo.SubAsync(ctx, s, temp, ones, r.value); err == nil {
			err = t.eo.MulAsync(ctx, s, temp, temp, r.value)
		}
		if err == nil {
			err = t.eo.MulAsync(ctx, s, temp, temp, g)
		}
	case rule.ReLU:
		if err = t.eo.SignAsync(ctx, s, temp, r.value); err == nil {
			err = t.eo.MulAsync(ctx, s, temp, temp, g)
		}
	case rule.Softplus:
		if err = t.eo.SigmoidAsync(ctx, s, temp, a.value); err == nil {
			err = t.eo.MulAsync(ctx, s, temp, temp, g)
		}
	case rule.Abs:
		if err = t.eo.SignAsync(ctx, s, temp, a.value); err == nil {
			err = t.eo.MulAsync(ctx, s, temp, temp, g)
		}
	case rule.Pow:
		factor = r.p
		if err = t.eo.PowAsync(ctx, s, temp, a.value, T(r.p-1)); err == nil {
			err = t.eo.MulAsync(ctx, s, temp, temp, g)
		}
	default:
		return autodiff.ErrOperation
	}
	if err != nil {
		return err
	}
	return t.vo.AXPYAsync(ctx, s, a.grad, temp, T(factor))
}
