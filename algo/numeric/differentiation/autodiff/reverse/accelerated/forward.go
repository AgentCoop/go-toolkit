package accelerated

import (
	"context"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/algo/numeric/differentiation/autodiff/rule"
	"math"
)

// Unary records an elementwise operation. The Pow exponent is constant.
func (t *Tape) Unary(ctx context.Context, op rule.Unary, x Tensor, p float64) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	if op > rule.Pow {
		return Tensor{}, autodiff.ErrOperation
	}
	if op == rule.Pow && (math.IsNaN(p) || math.IsInf(p, 0)) {
		return Tensor{}, autodiff.ErrNonFinite
	}
	r, err := t.allocate(ctx, a.rows, a.cols, a.active, unary)
	if err != nil {
		return Tensor{}, err
	}
	r.u, r.p = op, p
	v, s := r.value, t.stream
	switch op {
	case rule.Neg:
		err = eo.NegAsync(ctx, s, v, a.value)
	case rule.Square:
		err = eo.SquareAsync(ctx, s, v, a.value)
	case rule.Exp:
		err = eo.ExpAsync(ctx, s, v, a.value)
	case rule.Log:
		err = eo.LogAsync(ctx, s, v, a.value)
	case rule.Sqrt:
		err = eo.SqrtAsync(ctx, s, v, a.value)
	case rule.Sin:
		err = eo.SinAsync(ctx, s, v, a.value)
	case rule.Cos:
		err = eo.CosAsync(ctx, s, v, a.value)
	case rule.Tanh:
		err = eo.TanhAsync(ctx, s, v, a.value)
	case rule.Sigmoid:
		err = eo.SigmoidAsync(ctx, s, v, a.value)
	case rule.ReLU:
		err = eo.ReLUAsync(ctx, s, v, a.value)
	case rule.Softplus:
		err = eo.SoftplusAsync(ctx, s, v, a.value)
	case rule.Abs:
		err = eo.AbsAsync(ctx, s, v, a.value)
	case rule.Pow:
		err = eo.PowAsync(ctx, s, v, a.value, p)
	}
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}

func (t *Tape) Binary(ctx context.Context, op rule.Binary, x, y Tensor) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	b, err := t.get(y)
	if err != nil {
		return Tensor{}, err
	}
	if a.rows != b.rows || a.cols != b.cols {
		return Tensor{}, autodiff.ErrDimension
	}
	if op > rule.Div {
		return Tensor{}, autodiff.ErrOperation
	}
	r, err := t.allocate(ctx, a.rows, a.cols, a.active || b.active, binary)
	if err != nil {
		return Tensor{}, err
	}
	r.b = op
	v, s := r.value, t.stream
	switch op {
	case rule.Add:
		err = eo.AddAsync(ctx, s, v, a.value, b.value)
	case rule.Sub:
		err = eo.SubAsync(ctx, s, v, a.value, b.value)
	case rule.Mul:
		err = eo.MulAsync(ctx, s, v, a.value, b.value)
	case rule.Div:
		err = eo.DivAsync(ctx, s, v, a.value, b.value)
	}
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x, y)
}

func (t *Tape) Add(ctx context.Context, x, y Tensor) (Tensor, error) {
	return t.Binary(ctx, rule.Add, x, y)
}
func (t *Tape) Sub(ctx context.Context, x, y Tensor) (Tensor, error) {
	return t.Binary(ctx, rule.Sub, x, y)
}
func (t *Tape) Mul(ctx context.Context, x, y Tensor) (Tensor, error) {
	return t.Binary(ctx, rule.Mul, x, y)
}
func (t *Tape) Div(ctx context.Context, x, y Tensor) (Tensor, error) {
	return t.Binary(ctx, rule.Div, x, y)
}
func (t *Tape) Square(ctx context.Context, x Tensor) (Tensor, error) {
	return t.Unary(ctx, rule.Square, x, 0)
}
func (t *Tape) ReLU(ctx context.Context, x Tensor) (Tensor, error) {
	return t.Unary(ctx, rule.ReLU, x, 0)
}
func (t *Tape) Sigmoid(ctx context.Context, x Tensor) (Tensor, error) {
	return t.Unary(ctx, rule.Sigmoid, x, 0)
}
func (t *Tape) Tanh(ctx context.Context, x Tensor) (Tensor, error) {
	return t.Unary(ctx, rule.Tanh, x, 0)
}
func (t *Tape) Exp(ctx context.Context, x Tensor) (Tensor, error) {
	return t.Unary(ctx, rule.Exp, x, 0)
}
func (t *Tape) Log(ctx context.Context, x Tensor) (Tensor, error) {
	return t.Unary(ctx, rule.Log, x, 0)
}

func (t *Tape) Scale(ctx context.Context, x Tensor, p float64) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	if math.IsNaN(p) || math.IsInf(p, 0) {
		return Tensor{}, autodiff.ErrNonFinite
	}
	r, err := t.allocate(ctx, a.rows, a.cols, a.active, scale)
	if err != nil {
		return Tensor{}, err
	}
	r.p = p
	if err = vo.CopyAsync(ctx, t.stream, r.value, a.value); err != nil {
		return Tensor{}, t.fail(err)
	}
	if err = vo.ScaleAsync(ctx, t.stream, r.value, p); err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}
func (t *Tape) aggregate(ctx context.Context, x Tensor, op operation) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	r, err := t.allocate(ctx, 1, 1, a.active, op)
	if err != nil {
		return Tensor{}, err
	}
	if op == mean {
		err = ro.MeanAsync(ctx, t.stream, r.value, a.value)
	} else {
		err = ro.SumAsync(ctx, t.stream, r.value, a.value)
	}
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}
func (t *Tape) Sum(ctx context.Context, x Tensor) (Tensor, error)  { return t.aggregate(ctx, x, sum) }
func (t *Tape) Mean(ctx context.Context, x Tensor) (Tensor, error) { return t.aggregate(ctx, x, mean) }

func (t *Tape) MatMul(ctx context.Context, x, y Tensor) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	b, err := t.get(y)
	if err != nil {
		return Tensor{}, err
	}
	if a.cols != b.rows {
		return Tensor{}, autodiff.ErrDimension
	}
	r, err := t.allocate(ctx, a.rows, b.cols, a.active || b.active, matmul)
	if err != nil {
		return Tensor{}, err
	}
	err = lo.GEMMAsync(ctx, t.stream, matrix(r.value, r.rows, r.cols), matrix(a.value, a.rows, a.cols), matrix(b.value, b.rows, b.cols), 1, 0)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x, y)
}
func (t *Tape) Transpose(ctx context.Context, x Tensor) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	r, err := t.allocate(ctx, a.cols, a.rows, a.active, transpose)
	if err != nil {
		return Tensor{}, err
	}
	err = lo.TransposeCopyAsync(ctx, t.stream, matrix(r.value, r.rows, r.cols), matrix(a.value, a.rows, a.cols))
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}

// AddBias broadcasts a 1-by-P row over the N-by-P input. This is a specific
// row broadcast for dense affine layers, not a general broadcasting API.
func (t *Tape) AddBias(ctx context.Context, x, bias Tensor) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	b, err := t.get(bias)
	if err != nil {
		return Tensor{}, err
	}
	if b.rows != 1 || b.cols != a.cols {
		return Tensor{}, autodiff.ErrDimension
	}
	r, err := t.allocate(ctx, a.rows, a.cols, a.active || b.active, addBias)
	if err != nil {
		return Tensor{}, err
	}
	ones, err := t.oneVector(ctx, a.rows)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	if err = vo.CopyAsync(ctx, t.stream, r.value, a.value); err != nil {
		return Tensor{}, t.fail(err)
	}
	err = lo.GEMMAsync(ctx, t.stream, matrix(r.value, r.rows, r.cols), matrix(ones, a.rows, 1), matrix(b.value, b.rows, b.cols), 1, 1)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x, bias)
}

// SumRows reduces an N-by-P matrix to a 1-by-P vector.
func (t *Tape) SumRows(ctx context.Context, x Tensor) (Tensor, error) {
	if err := t.check(ctx); err != nil {
		return Tensor{}, err
	}
	a, err := t.get(x)
	if err != nil {
		return Tensor{}, err
	}
	r, err := t.allocate(ctx, 1, a.cols, a.active, sumRows)
	if err != nil {
		return Tensor{}, err
	}
	ones, err := t.oneVector(ctx, a.rows)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	err = lo.GEMMAsync(ctx, t.stream, matrix(r.value, 1, a.cols), matrix(ones, 1, a.rows), matrix(a.value, a.rows, a.cols), 1, 0)
	if err != nil {
		return Tensor{}, t.fail(err)
	}
	return t.makeRecord(ctx, r, x)
}
